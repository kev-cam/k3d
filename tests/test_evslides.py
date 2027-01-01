#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test evslides.py on a made-up talk.

Six pages are drawn (one is the page before it with a line added), and shown in the order
1 2 3 4 5 2 6 on a tilted display in a dim room. The camera video has noise, a dark shape that
walks in front of the display twice (once across a page change), something big and dark that
covers a quarter of the display for two seconds, a moving red dot, a pan with a zoom, and a
sudden drop in exposure. For the last three seconds the display is switched off
and only shows a faint moving reflection. A second camera has the top of the display outside
its picture. A third video is a clean screen recording of the same pages at the same times.

A last, short camera video starts with two slides that are not in the deck. Both carry the same
logo, small on the first and large on the second, and the presenter steps aside and nudges the
camera as the slide changes:
the logo must not be taken for the whole display moving. Two pages of the deck follow. The tool is
also started with the display in a wrong place, almost outside the picture, and must find it again.

In one more video a presenter in a light, striped shirt walks about in front of two slides. With
masks of the presenter given (--people, --stills), just the two slides must come out, in clean
pictures without the presenter.

Pages 1 to 5 flipped past at six a second in a screen recording must all be found with a deck.

A talk may use slides that were added after the deck was handed over. Six slides that are not in
the deck are shown between three pages of it: none of the six may be reported as a page of the
deck. Two have the deck's template with other contents, differently arranged. (Not tested, because
it does not work: an added slide that has the same arrangement as a page, with only the words
changed.) Four have dark bands at the top and the bottom, the top left corner of the display is
outside the picture, and the recording is worked on in two parts that meet at one of these four:
its bright middle must not be taken for the whole display.

Checked: the page order; every change within half a second (and within a frame for the screen
recording); the display's corners within 3 pixels at every sample; the dark display reported as
blank and not as slides; with no deck, six distinct slides saved and the same order found, also
by the second camera; the two recordings' change times agree; and in the logo video all four
slides in order with the corners right.

  test_evslides.py [TOOL]     test another copy of the tool

Needs ffmpeg, numpy and OpenCV. Takes two to three minutes.
"""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("test_evslides: needs OpenCV (cv2); run with a Python that has it")

TOOL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evslides.py")
FPS, W, H = 30, 960, 540
ORDER = [1, 2, 3, 4, 5, 2, 6]
CUTS = [150, 330, 510, 690, 960, 1110]          # first frame of each following page
FRAMES = 1380
OFF = 1290                                      # the display is switched off from this frame on
Q0 = np.array([[300, 110], [760, 140], [750, 400], [290, 360]], np.float64)   # display in the room picture
FONT = cv2.FONT_HERSHEY_SIMPLEX
WORDS = ("power device field voltage current loss switch gate drain layer oxide trench band gap thermal "
         "model growth doping mobility contact barrier channel module converter rating stress margin").split()
fails = 0                                       # checks that failed


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""), flush=True)


def make_pages(rng):
    pages = []
    for n in range(6):
        if n == 3:                                   # page 4 = page 3 with one more line
            im = pages[2].copy()
            cv2.putText(im, "+ and one more point appears here", (150, 560), FONT, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
            pages.append(im)
            continue
        im = np.full((720, 1280, 3), 248, np.uint8)
        cv2.putText(im, f"Topic {n + 1}: " + " ".join(rng.choice(WORDS, 3)), (50, 70), FONT, 1.5, (120, 50, 20), 3, cv2.LINE_AA)
        cv2.line(im, (50, 95), (1230, 95), (120, 50, 20), 3)
        cv2.line(im, (50, 668), (1230, 668), (120, 50, 20), 2)
        cv2.circle(im, (80, 694), 12, (40, 40, 190), -1)
        cv2.putText(im, "Institute of Examples", (105, 702), FONT, 0.7, (70, 70, 70), 2, cv2.LINE_AA)
        y = 160
        for _ in range(int(rng.integers(3, 6))):
            cv2.putText(im, "- " + " ".join(rng.choice(WORDS, int(rng.integers(3, 6)))), (80, y), FONT, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
            y += 62
        x0, y0 = 760, int(rng.integers(150, 260))          # a small chart
        cv2.rectangle(im, (x0, y0), (x0 + 420, y0 + 300), (60, 60, 60), 2)
        for c in ((200, 60, 30), (30, 140, 30), (30, 30, 200)):
            pts = np.stack([np.linspace(x0 + 10, x0 + 410, 12), y0 + 280 - np.cumsum(rng.uniform(0, 45, 12))], 1)
            cv2.polylines(im, [pts.astype(np.int32)], False, c, 3, cv2.LINE_AA)
        for _ in range(3):
            p = (int(rng.integers(x0 + 30, x0 + 380)), int(rng.integers(y0 + 30, y0 + 250)))
            cv2.circle(im, p, int(rng.integers(8, 22)), tuple(int(v) for v in rng.integers(0, 200, 3)), -1)
        pages.append(im)
    return pages


def page_at(k):
    return ORDER[int(np.searchsorted(CUTS, k, side="right"))]


def camera(k, cut=False):
    """Centre of view in the room picture, and zoom, at frame k (pan and zoom from 26 to 28.5 s).
    cut: a second camera position, with the top of the display outside the picture."""
    u = float(np.clip((k - 780) / 75.0, 0, 1))
    u = u * u * (3 - 2 * u)
    if cut:
        return np.array([700 + 30 * u, 425 + 8 * u]), 1 + 0.05 * u
    return np.array([550 + 50 * u, 320 - 15 * u]), 1 + 0.08 * u


def true_quad(k, cut=False):
    c, z = camera(k, cut)
    return z * (Q0 - c) + np.array([W / 2, H / 2])


def person(im, x):
    x = int(x)
    cv2.rectangle(im, (x - 45, 175), (x + 45, H), (24, 22, 20), -1)
    cv2.circle(im, (x, 140), 38, (30, 26, 24), -1)


def encode(path, w, h):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                             "-crf", "18", "-g", "15", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)


def make_videos(d, pages, rng):
    RW, RH = 1300, 760
    room = cv2.resize(rng.normal(42, 14, (48, 82)).astype(np.float32), (RW, RH), interpolation=cv2.INTER_CUBIC)
    room = np.clip(cv2.merge([room, room * 0.95, room * 0.9]), 5, 110).astype(np.uint8)
    for _ in range(20):                                     # furniture, so the room has edges
        x, y = int(rng.integers(0, RW - 100)), int(rng.integers(0, RH - 80))
        cv2.rectangle(room, (x, y), (x + int(rng.integers(30, 160)), y + int(rng.integers(20, 120))),
                      tuple(int(v) for v in rng.integers(15, 95, 3)), -1 if rng.random() < 0.6 else 3)
    cen = Q0.mean(0)
    cv2.fillConvexPoly(room, np.round(cen + (Q0 - cen) * 1.06).astype(np.int32), (8, 8, 8))     # the bezel
    src = np.array([[-.5, -.5], [639.5, -.5], [639.5, 359.5], [-.5, 359.5]], np.float32)
    Hp = cv2.getPerspectiveTransform(src, Q0.astype(np.float32))
    mask = cv2.warpPerspective(np.full((360, 640), 255, np.uint8), Hp, (RW, RH)) > 127
    rooms = []
    for p in pages:
        r = room.copy()
        r[mask] = cv2.warpPerspective(cv2.resize(p, (640, 360), interpolation=cv2.INTER_AREA), Hp, (RW, RH))[mask]
        rooms.append(r)
    noise = [rng.normal(0, 3.5, (H, W, 3)).astype(np.int16) for _ in range(7)]
    cam, scr = encode(os.path.join(d, "camera.mp4"), W, H), encode(os.path.join(d, "screen.mp4"), 1280, 720)
    cut = encode(os.path.join(d, "cut.mp4"), W, H)
    for k in range(FRAMES):
        p = page_at(k)
        scene = rooms[p - 1]
        if k >= OFF:                                        # display off: the dark glass and a moving reflection
            scene = room.copy()
            cv2.circle(scene, (int(cen[0] + 120 * np.sin(k / 9.0)), int(cen[1] + 40 * np.cos(k / 7.0))), 45, (30, 27, 25), -1)
            scene[~mask] = room[~mask]
        c, z = camera(k, True)                              # the second camera: no extras, only noise
        M = np.float64([[z, 0, W / 2 - z * c[0]], [0, z, H / 2 - z * c[1]]])
        im = cv2.warpAffine(scene, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.int16)
        cut.stdin.write(np.clip(im + noise[(k + 3) % 7], 0, 255).astype(np.uint8).tobytes())
        c, z = camera(k)
        M = np.float64([[z, 0, W / 2 - z * c[0]], [0, z, H / 2 - z * c[1]]])
        im = cv2.warpAffine(scene, M, (W, H), flags=cv2.INTER_LINEAR)
        if 285 <= k < 375:
            person(im, 150 + (k - 285) * 650 / 90)
        if 570 <= k < 660:
            person(im, 800 - (k - 570) * 650 / 90)
        if 420 <= k < 480:                                  # something big and dark, close to the camera
            cv2.fillConvexPoly(im, np.array([[0, 0], [620, 0], [0, 420]], np.int32), (18, 16, 15))
        if 390 <= k < 480:                                  # a red dot wandering over the display
            q = true_quad(k)
            a, b = 0.5 + 0.35 * np.sin(k / 9.0), 0.5 + 0.3 * np.cos(k / 13.0)
            pt = (q[0] * (1 - a) + q[1] * a) * (1 - b) + (q[3] * (1 - a) + q[2] * a) * b
            cv2.circle(im, (int(pt[0]), int(pt[1])), 3, (70, 70, 255), -1, cv2.LINE_AA)
        f = im.astype(np.int16)
        if k >= 1035:                                       # exposure drops at 34.5 s
            f = (f * 0.62).astype(np.int16)
        cam.stdin.write(np.clip(f + noise[k % 7], 0, 255).astype(np.uint8).tobytes())
        scr.stdin.write(pages[p - 1].tobytes())
    for e in (cam, scr, cut):
        e.stdin.close()
        if e.wait():
            sys.exit("test_evslides: ffmpeg could not write the test video")


LQ = np.array([[-30, 40], [620, 48], [612, 410], [-28, 404]], np.float64)   # display in the logo video
LCUTS, LFRAMES = [180, 360, 540], 720


def nudge(k):
    """How far the logo video's camera has been pushed at frame k."""
    return np.array([2.6, -1.9]) * float(np.clip((k - LCUTS[0] + 3) / 6.0, 0, 1))


def make_logo_video(path, pages, rng):
    """Two slides with the same logo, small then large, then pages 1 and 2 of the deck. The left
    edge of the display is outside the picture, and the room is dark and has little in it."""
    logo = np.full((260, 420, 3), 248, np.uint8)
    for _ in range(60):
        c = tuple(int(v) for v in rng.integers(0, 190, 3))
        x, y = int(rng.integers(10, 380)), int(rng.integers(10, 220))
        cv2.rectangle(logo, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(8, 40))), c, -1 if rng.random() < 0.5 else 3)
    one = np.full((720, 1280, 3), 248, np.uint8)
    cv2.putText(one, "News from the chapter", (380, 90), FONT, 1.6, (40, 40, 40), 3, cv2.LINE_AA)
    cv2.rectangle(one, (200, 180), (1100, 430), (200, 90, 40), -1)
    one[500:690, 30:30 + 307] = cv2.resize(logo, (307, 190), interpolation=cv2.INTER_AREA)
    two = np.full((720, 1280, 3), 248, np.uint8)
    two[20:20 + 390, 420:420 + 630] = cv2.resize(logo, (630, 390), interpolation=cv2.INTER_CUBIC)
    cv2.putText(two, "Thank you for coming", (380, 560), FONT, 1.8, (20, 20, 20), 4, cv2.LINE_AA)
    shows = [one, two, pages[0], pages[1]]
    e = encode(path, W, H)
    wall = cv2.resize(rng.normal(24, 7, (H // 40, W // 40)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    wall = np.clip(cv2.merge([wall, wall * 0.95, wall * 0.9]), 5, 60)
    noise = [rng.normal(0, 2.0, (H, W, 3)).astype(np.int16) for _ in range(7)]
    src = np.array([[-.5, -.5], [639.5, -.5], [639.5, 359.5], [-.5, 359.5]], np.float32)
    for k in range(LFRAMES):
        q = LQ + nudge(k)
        x, y = nudge(k)
        im = cv2.warpAffine(wall, np.float64([[1, 0, x], [0, 1, y]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.uint8)
        m = q.mean(0)
        cv2.fillConvexPoly(im, np.round(m + (q - m) * 1.03).astype(np.int32), (6, 6, 6))
        px = 740 + int(70 * np.clip((k - LCUTS[0] + 5) / 10.0, 0, 1))                           # the presenter
        cv2.rectangle(im, (px - 60, 190), (px + 60, H), (12, 11, 10), -1)
        cv2.circle(im, (px, 150), 45, (14, 12, 12), -1)
        cv2.rectangle(im, (px - 10, 260), (px + 25, 285), (60, 58, 55), -1)
        page = cv2.resize(shows[int(np.searchsorted(LCUTS, k, side="right"))], (640, 360), interpolation=cv2.INTER_AREA)
        Hp = cv2.getPerspectiveTransform(src, q.astype(np.float32))
        mask = cv2.warpPerspective(np.full((360, 640), 255, np.uint8), Hp, (W, H)) > 127
        im[mask] = cv2.warpPerspective(page, Hp, (W, H))[mask]
        e.stdin.write(np.clip(im.astype(np.int16) + noise[k % 7], 0, 255).astype(np.uint8).tobytes())
    e.stdin.close()
    if e.wait():
        sys.exit("test_evslides: ffmpeg could not write the test video")


PCUT, PFRAMES = 200, 420


def make_people_video(d, pages, rng):
    """Pages 1 and 3 with a presenter in front; the folder d/people gets masks and frames every half second."""
    os.mkdir(os.path.join(d, "people"))
    e = encode(os.path.join(d, "presenter.mp4"), W, H)
    wall = np.full((H, W, 3), 30, np.uint8)
    for _ in range(12):
        x, y = int(rng.integers(0, W - 100)), int(rng.integers(0, H - 80))
        cv2.rectangle(wall, (x, y), (x + int(rng.integers(30, 160)), y + int(rng.integers(20, 120))), tuple(int(v) for v in rng.integers(15, 90, 3)), -1)
    q = Q0 - [60, 20]
    cen = q.mean(0)
    cv2.fillConvexPoly(wall, np.round(cen + (q - cen) * 1.06).astype(np.int32), (8, 8, 8))
    src = np.array([[-.5, -.5], [639.5, -.5], [639.5, 359.5], [-.5, 359.5]], np.float32)
    Hp = cv2.getPerspectiveTransform(src, q.astype(np.float32))
    mask = cv2.warpPerspective(np.full((360, 640), 255, np.uint8), Hp, (W, H)) > 127
    rooms = []
    for p in (pages[0], pages[2]):
        r = wall.copy()
        r[mask] = cv2.warpPerspective(cv2.resize(p, (640, 360), interpolation=cv2.INTER_AREA), Hp, (W, H))[mask]
        rooms.append(r)
    noise = [rng.normal(0, 2.5, (H, W, 3)).astype(np.int16) for _ in range(7)]
    frames = []
    for k in range(PFRAMES):
        im, m = rooms[k >= PCUT].copy(), np.zeros((H, W), np.uint8)
        stops = [300, 300, 470, 470, 380, 380, 620, 620]        # where the presenter stands, two seconds each way
        x = int(np.interp(k, np.linspace(30, PFRAMES, len(stops)), stops))
        cv2.ellipse(im, (x, 450), (75, 170), 0, 0, 360, (205, 200, 195), -1)
        for dx in range(-60, 61, 24):
            cv2.line(im, (x + dx, 340), (x + dx, H), (120, 90, 60), 5)
        cv2.circle(im, (x, 260), 36, (60, 45, 40), -1)
        cv2.circle(im, (x + 8, 272), 24, (150, 170, 200), -1)
        cv2.ellipse(m, (x, 450), (75, 170), 0, 0, 360, 255, -1)
        cv2.rectangle(m, (x - 64, 338), (x + 64, H), 255, -1)
        cv2.circle(m, (x, 260), 36, 255, -1)
        im = np.clip(im.astype(np.int16) + noise[k % 7], 0, 255).astype(np.uint8)
        e.stdin.write(im.tobytes())
        if k % 15 == 0:
            n = f"presenter_{k * 1000 // FPS:09d}"
            cv2.imwrite(os.path.join(d, "people", n + ".png"), cv2.dilate(m, np.ones((9, 9), np.uint8)))
            cv2.imwrite(os.path.join(d, "people", n + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            frames.append({"mask": n + ".png", "file": 0, "t_cam": k / FPS})
    e.stdin.close()
    if e.wait():
        sys.exit("test_evslides: ffmpeg could not write the test video")
    with open(os.path.join(d, "people", "index.json"), "w") as f:
        json.dump({"sources": [os.path.join(d, "presenter.mp4")], "frames": frames}, f)


def check_people(rec, folder, pages):
    tl = rec["timeline"]
    got = [(e["kind"], e["page"]) for e in tl]
    check("presenter in front, with masks: two slides", got == [("captured", 1), ("captured", 2)], f"got {got}")
    if len(tl) != 2:
        return
    err = tl[1]["start_own"] - (PCUT - 0.5) / FPS
    check("presenter in front, with masks: the change to the frame", abs(err) < 1 / FPS, f"off by {err * FPS:+.2f} frames")
    worst = []
    for e, p in zip(tl, (pages[0], pages[2])):
        im = cv2.imread(os.path.join(folder, e["image"]))
        ref = cv2.resize(p, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_AREA)
        d = np.abs(cv2.GaussianBlur(im, (0, 0), 3).astype(float) - cv2.GaussianBlur(ref, (0, 0), 3)).mean(2)
        worst.append(float(np.percentile(d, 99.5)))
    check("presenter in front, with masks: the presenter is not in the saved pictures", max(worst) < 30 and
          max(e["covered"] for e in tl) < 0.01, f"differences up to {max(worst):.0f} of 255; still covered "
          + " ".join(f"{e['covered']:.3f}" for e in tl))


def make_flip_video(path, pages):
    """Page 6, then pages 5 to 1 for a sixth of a second each, and page 1 stays."""
    e = encode(path, 1280, 720)
    for k in range(180):
        e.stdin.write(pages[5 if k < 78 else max(0, 4 - (k - 78) // 5)].tobytes())
    e.stdin.close()
    if e.wait():
        sys.exit("test_evslides: ffmpeg could not write the test video")


def check_flip(rec):
    got = [(e["page"], e["start_own"]) for e in rec["timeline"]]
    check("pages flipped past: all found", [p for p, _ in got] == [6, 5, 4, 3, 2, 1], f"got {[p for p, _ in got]}")
    if len(got) == 6:
        err = [(t - (77.5 + 5 * k) / FPS) * FPS for k, (_, t) in enumerate(got[1:])]
        check("pages flipped past: each change within a frame", max(abs(x) for x in err) <= 1, "errors in frames: " + " ".join(f"{x:+.2f}" for x in err))


AQ = Q0 - [60, 125]                             # display in the video with added slides


def make_added_video(path, pages, rng):
    """Pages 1, 2 and 3 of the deck with slides between them that only share its template. Returns what is shown."""
    other = make_pages(rng)
    for n in (0, 1, 2, 4, 5):                                   # the chart is where the deck has it; the text is lower, and further in
        im = other[n].copy()
        im[110:655, :750] = 248
        im[245:575, 110:750] = other[n][125:455, 50:690]
        other[n] = im
    banded = [other[n].copy() for n in (1, 2, 4, 3)]
    for n, im in enumerate(banded):
        im[:110] = im[660:] = (52, 30, 24)                      # dark bands
        cv2.putText(im, f"Results of test {n + 1}", (50, 70), FONT, 1.5, (150, 140, 130), 3, cv2.LINE_AA)
    shows = [pages[0], *banded, pages[1], other[0], other[5], pages[2]]
    e = encode(path, W, H)
    q = AQ
    wall = np.full((H, W, 3), 34, np.uint8)
    for _ in range(12):
        x, y = int(rng.integers(0, W - 100)), int(rng.integers(0, H - 80))
        cv2.rectangle(wall, (x, y), (x + int(rng.integers(30, 160)), y + int(rng.integers(20, 120))), tuple(int(v) for v in rng.integers(15, 90, 3)), -1)
    m = q.mean(0)
    cv2.fillConvexPoly(wall, np.round(m + (q - m) * 1.06).astype(np.int32), (8, 8, 8))
    src = np.array([[-.5, -.5], [639.5, -.5], [639.5, 359.5], [-.5, 359.5]], np.float32)
    Hp = cv2.getPerspectiveTransform(src, q.astype(np.float32))
    mask = cv2.warpPerspective(np.full((360, 640), 255, np.uint8), Hp, (W, H)) > 127
    noise = [rng.normal(0, 3.0, (H, W, 3)).astype(np.int16) for _ in range(7)]
    for n, page in enumerate(shows):
        im = wall.copy()
        im[mask] = cv2.warpPerspective(cv2.resize(page, (640, 360), interpolation=cv2.INTER_AREA), Hp, (W, H))[mask]
        im = cv2.GaussianBlur(im, (0, 0), 0.8).astype(np.int16)
        for k in range(150):
            e.stdin.write(np.clip(im + noise[(n * 150 + k) % 7], 0, 255).astype(np.uint8).tobytes())
    e.stdin.close()
    if e.wait():
        sys.exit("test_evslides: ffmpeg could not write the test video")


def check_added(rec):
    got = [e["page"] if e["kind"] == "deck" else e["kind"] for e in rec["timeline"]]
    want = [1] + ["captured"] * 4 + [2] + ["captured"] * 2 + [3]
    check("slides that are not in the deck: not taken for its pages", got == want, f"got {got}")
    err = [np.linalg.norm(np.array(q) - AQ, axis=1).max() for q in rec["corners"]["quad"]]
    check("a slide with dark bands where two parts meet: corners right", max(err) <= 3.0, f"worst {max(err):.2f} pixels, in {len(err)} samples")


def check_logo(rec):
    tl = rec["timeline"]
    got = [(e["kind"], e["page"]) for e in tl if e["kind"] != "brief"]
    want = [("captured", None), ("captured", None), ("deck", 1), ("deck", 2)]
    check("same logo on two slides: four slides in order", got == want, f"got {got}")
    c = rec["corners"]
    # the left edge is outside the picture: before a page of the deck is matched only the right side can be known
    err = [np.linalg.norm(np.array(q) - (LQ + nudge(t * FPS)), axis=1)[slice(None) if t > LCUTS[1] / FPS + 1 else slice(1, 3)].max()
           for t, q in zip(c["t_own"], c["quad"])]
    check("same logo on two slides: the display stays where it is", max(err) <= 4.0, f"worst {max(err):.2f} pixels")


def check_wrong_place(deck, video):
    """Start from a place almost outside the picture: nothing may be recognised there, and the
    display must be found again within three samples."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("evslides_under_test", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    dk = m.Deck(deck)
    info = m.probe(video)
    tr = m.Tracker(dk.geo, dk, W, H)
    bad = np.array([[127, -1043], [2155, -985], [1948, 60], [141, 40]], np.float64)
    tr.H = m.h_of(bad, dk.geo.cw, dk.geo.ch)
    n = 0
    for t, g in m.read_frames(info, LCUTS[1] / FPS + 1, LCUTS[1] / FPS + 4.5, W, H, every=0.48):
        if n == 0:
            q = tr.observe(g, tr.H)["qbest"]
            check("almost nothing of the display in the picture: no page recognised", q < m.Q_FEAT, f"quality {q:.2f}")
        tr.add(t, 0, g)
        n += 1
        if n == 3:
            break
    err = np.linalg.norm(m.quad_of(tr.H, dk.geo) - (LQ + nudge(LFRAMES)), axis=1).max() if tr.H is not None else 1e9
    check("started in a wrong place, the display is found again", err <= 3.0, f"corners off by {err:.2f} pixels after {n} samples")


def check_blip(deck):
    """Someone in front of page 2 for three seconds makes it a poor match, but it is still that page. So
    does the camera's exposure, which takes a few seconds to settle after the change from page 1."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("evslides_under_test", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    dk = m.Deck(deck)
    tr = m.Tracker(dk.geo, dk, W, H)
    detail = 250.0
    for k in range(40):
        share = np.full(dk.n, 0.9)                              # of the detail, how much is different from each page
        share[1] = 0.5 if 25 <= k < 31 else max(0.15, 0.55 - 0.03 * (k - 5))
        if k < 5:
            share[:2] = 0.15, 0.9
        tr.t.append(k / 2); tr.valid.append(True); tr.top.append(200.0)
        tr.cost.append(np.append(m.C0 + share * detail, m.C0 + m.KAPPA * detail).astype(np.float32))
    got = tr.label().tolist()
    check("a page that is hard to see for a few seconds is still that page", got == [0] * 5 + [1] * 35, f"got {got}")


def check_weak_match(deck):
    """A few points of a slide's template agree with a page of the deck in a skewed place. With a poor
    match that must not move the display; a camera move, or a good match, may."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("evslides_under_test", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    dk = m.Deck(deck)
    h = lambda q: m.h_of(np.array(q, np.float64), dk.geo.cw, dk.geo.ch)
    got = []
    for move, q in (([[-110, -14], [-70, -9], [0, 0], [5, 0]], 0.52), ([[30, 12]] * 4, 0.52), ([[-110, -14], [-70, -9], [0, 0], [5, 0]], 0.85)):
        tr = m.Tracker(dk.geo, dk, W, H)
        tr.keys = lambda g, roi=None: (None, np.zeros((50, 128), np.float32))
        tr.match = lambda pages, pts, des: [(h(Q0 + np.array(move)), 0, 30)]
        tr.observe = lambda g, hh: {"best": 0, "qbest": q, "H": hh}
        got.append(tr.by_features(None, {"H": h(Q0), "best": 3, "qbest": 0.4, "cost": np.zeros(dk.n + 1)}, 0.0) is not None)
    check("a weak match in a skewed place is not believed", got == [False, True, True], f"got {got}")


def check_strips():
    """The plain middle of a slide with a dark title band is not the display in a new place."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("evslides_under_test", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    on = lambda u, v: (Q0[0] * (1 - u) + Q0[1] * u) * (1 - v) + (Q0[3] * (1 - u) + Q0[2] * u) * v      # a point of the display
    box = lambda u0, u1, v0, v1: np.array([on(u0, v0), on(u1, v0), on(u1, v1), on(u0, v1)])
    f = lambda q: m.strips_off(q, Q0, 2.5)
    cen = Q0.mean(0)
    got = [f(box(0, 1, .12, .93)), f(box(0, 1, .1, 1)), f(box(.2, 1, 0, 1)),
           f(Q0 + [14, 0]), f(Q0 + [0, 40]), f(cen + 0.9 * (Q0 - cen)), f(cen + 1.1 * (Q0 - cen))]
    check("a display with a strip missing is told from a camera that moved", got == [True] * 3 + [False] * 4, f"got {got}")


def run(*args):
    r = subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
    if "--jobs" in args and "2 parts side by side" not in r.stderr:
        print("--jobs 2 did not split the recording")
        return False
    return r.returncode == 0


def check_off(name, rec):
    """The display goes dark at the end: one blank entry, starting when it was switched off."""
    tl = rec["timeline"]
    err = tl[-1]["start_own"] - (OFF - 0.5) / FPS
    check(f"{name}: the dark display at the end is reported as blank", tl[-1]["kind"] == "blank" and abs(err) <= 0.5
          and sum(e["kind"] == "blank" for e in tl) == 1, f"last entry {tl[-1]['kind']}, start off by {err * FPS:+.2f} frames")


def check_timeline(name, rec, tol, key):
    tl = [e for e in rec["timeline"] if e["kind"] not in ("unseen", "blank")]
    got = [e[key] for e in tl]
    check(f"{name}: page order", got == ORDER, f"got {got}")
    if got != ORDER:
        return
    err = [tl[k + 1]["start_own"] - (c - 0.5) / FPS for k, c in enumerate(CUTS)]
    check(f"{name}: every change within {tol} s", max(abs(e) for e in err) <= tol,
          "errors in frames: " + " ".join(f"{e * FPS:+.2f}" for e in err))
    check(f"{name}: confidence", min(e["confidence"] for e in tl) > 0.5,
          "lowest %.2f" % min(e["confidence"] for e in tl))


def check_corners(name, rec, tol=3.0, cut=False):
    c = rec["corners"]
    err = np.array([np.linalg.norm(np.array(q) - true_quad(int(round(t * FPS)), cut), axis=1).max()
                    for t, q in zip(c["t_own"], c["quad"])])
    n = len(err)
    check(f"{name}: display found in at least 95% of samples", n >= 0.95 * FRAMES / FPS * rec["samples_per_second"], f"{n} samples")
    check(f"{name}: corners within {tol} pixels", n > 0 and err.max() <= tol,
          f"worst {err.max():.2f}, median {np.median(err):.2f}" if n else "none")


def main():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as d:
        deck = os.path.join(d, "deck")
        os.mkdir(deck)
        pages = make_pages(rng)
        for n, p in enumerate(pages):
            cv2.imwrite(os.path.join(deck, f"Page-{n + 1:02d}.png"), p)
        J = lambda n: os.path.join(d, n)
        load = lambda n: json.load(open(J(n)))
        with ThreadPoolExecutor(4) as pool:
            for f in [pool.submit(make_videos, d, pages, rng), pool.submit(make_logo_video, J("logo.mp4"), pages, np.random.default_rng(11)),
                      pool.submit(make_people_video, d, pages, np.random.default_rng(5)), pool.submit(make_flip_video, J("flip.mp4"), pages),
                      pool.submit(make_added_video, J("added.mp4"), pages, np.random.default_rng(23))]:
                f.result()
        # all runs of the tool, side by side
        pool = ThreadPoolExecutor(5)
        runs = {k: pool.submit(run, "track", J(v), *more, "-o", J(k)) for k, v, more in (
            ("cam.json", "camera.mp4", ["--deck", deck, "--sheet", J("sheet.jpg")]),
            ("scr.json", "screen.mp4", ["--screen", "--deck", deck]),
            ("nodeck.json", "camera.mp4", ["--save-deck", J("made")]),
            ("cut.json", "cut.mp4", ["--deck", deck]),
            ("cut2.json", "cut.mp4", ["--save-deck", J("made3")]),
            ("scr2.json", "screen.mp4", ["--screen", "--save-deck", J("made2")]),
            ("logo.json", "logo.mp4", ["--deck", deck, "--save-deck", J("made4")]),
            ("people.json", "presenter.mp4", ["--people", J("people"), "--stills", "--save-deck", J("made5")]),
            ("flip.json", "flip.mp4", ["--screen", "--deck", deck]),
            ("added.json", "added.mp4", ["--deck", deck, "--save-deck", J("made7"), "--jobs", "2"]),
            ("parts.json", "camera.mp4", ["--jobs", "2", "--save-deck", J("made6")]))}    # the camera video again in two parts: the same result
        done = lambda k: runs[k].result()

        ok = done("cam.json")
        check("camera with a deck runs", ok)
        if ok:
            rec = load("cam.json")
            check_timeline("camera with a deck", rec, 0.5, "page")
            check_off("camera with a deck", rec)
            check_corners("camera with a deck", rec)
            check("contact sheet written", os.path.getsize(J("sheet.jpg")) > 10000)

        ok = done("scr.json")
        check("screen recording with a deck runs", ok)
        if ok:
            check_timeline("screen recording", load("scr.json"), 1.0 / FPS, "page")

        ok = done("nodeck.json")
        check("camera with no deck runs", ok)
        if ok:
            rec = load("nodeck.json")
            made = sorted(os.listdir(J("made")))
            check("no deck: six distinct slides saved", len(made) == 6, f"{len(made)}: {made}")
            check_timeline("no deck", rec, 0.5, "page")
            check_off("no deck", rec)
            check_corners("no deck", rec)

        ok = done("cut.json")
        check("display partly outside the picture, with a deck, runs", ok)
        if ok:
            rec = load("cut.json")
            check_timeline("partly outside, with a deck", rec, 0.5, "page")
            check_corners("partly outside, with a deck", rec, cut=True)

        ok = done("cut2.json")
        check("display partly outside the picture, no deck, runs", ok)
        if ok:
            rec = load("cut2.json")
            check("partly outside, no deck: six slides saved", len(os.listdir(J("made3"))) == 6, f"{len(os.listdir(J('made3')))}")
            check_timeline("partly outside, no deck", rec, 0.5, "page")
            check_off("partly outside, no deck", rec)
            how = rec["corners"]["how"]
            check("partly outside, no deck: the display is followed through the pan", "t" in how, "how: " + how)

        ok = done("scr2.json")
        check("screen recording with no deck runs", ok)
        if ok:
            check("screen recording, no deck: six slides saved", len(os.listdir(J("made2"))) == 6)
            check_timeline("screen recording, no deck", load("scr2.json"), 1.0 / FPS, "page")

        if os.path.exists(J("cam.json")) and os.path.exists(J("scr.json")):
            ok = run("event", J("scr.json"), J("cam.json"), "-o", J("event.json"))
            check("event runs", ok)
            if ok:
                ev = load("event.json")
                c = ev["compare"][0] if ev["compare"] else None
                check("event: the two recordings' changes agree within a frame",
                      c is not None and c["changes_matched"] == len(CUTS) and abs(c["median_s"]) < 1 / FPS and c["max_s"] - c["min_s"] < 2 / FPS,
                      f"median {c['median_s'] * 1e3:+.1f} ms, range {c['min_s'] * 1e3:+.1f} to {c['max_s'] * 1e3:+.1f} ms" if c else "no comparison")
                check("event: timeline taken from the screen recording", ev["main_recording"] == "screen"
                      and [e["page"] for e in ev["timeline"]] == ORDER)
            rec = load("cam.json")                              # the third page of the camera's timeline made doubtful
            rec["timeline"][2]["doubtful"] = True
            e = rec["timeline"][4]                              # and the middle of the fifth taken for something else
            a, b = (2 * e["start"] + e["end"]) / 3, (e["start"] + 2 * e["end"]) / 3
            rec["timeline"][4:5] = [{**e, "end": a}, {**e, "start": a, "end": b, "kind": "captured", "page": None, "image": "extra-001.jpg"},
                                    {**e, "start": b}]
            with open(J("cam_d.json"), "w") as f:
                json.dump(rec, f)
            stop = CUTS[4] / FPS + 1.0
            ok = run("event", J("cam_d.json"), J("scr.json"), "--main", "camera", "-o", J("event2.json")) and \
                run("event", J("cam_d.json"), "--until", f"camera={stop}", "-o", J("event3.json"))
            check("event with a doubtful stretch runs", ok)
            if ok:
                tl = load("event2.json")["timeline"]
                check("event: a doubtful stretch and a wrong one are filled from the other recording", [e["page"] for e in tl if e["kind"] == "deck"] == ORDER
                      and tl[2]["from"] == "screen" and all(abs(a["end"] - b["start"]) < 0.02 for a, b in zip(tl, tl[1:])),
                      f"got {[(e['page'], e['from']) for e in tl]}")
                tl = load("event3.json")["timeline"]
                got = [e["page"] if e["kind"] == "deck" else e["kind"] for e in tl]
                check("event: with no other recording it is unseen, and --until cuts off the end",
                      got == [1, 2, "unseen", 4, 5, "captured", 5, 2, "unseen"] and abs(tl[-1]["start"] - stop) < 0.01, f"got {got}")
        ok = done("logo.json")
        check("same logo on two slides: runs", ok)
        if ok:
            check_logo(load("logo.json"))
        check_wrong_place(deck, J("logo.mp4"))
        check_strips()
        check_blip(deck)
        check_weak_match(deck)

        ok = done("people.json")
        check("presenter in front, with masks: runs", ok)
        if ok:
            check_people(load("people.json"), J("made5"), pages)

        ok = done("flip.json")
        check("pages flipped past: runs", ok)
        if ok:
            check_flip(load("flip.json"))

        ok = done("added.json")
        check("slides that are not in the deck: runs", ok)
        if ok:
            check_added(load("added.json"))

        ok = done("parts.json")
        check("in two parts: runs", ok)
        if ok:
            rec = load("parts.json")
            check_timeline("in two parts", rec, 0.5, "page")
            check_corners("in two parts", rec)
    print("all passed" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
