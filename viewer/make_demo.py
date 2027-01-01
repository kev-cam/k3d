#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Make a small made-up scene, to try the viewer without any recordings.

    python3 viewer/make_demo.py OUT_FOLDER [--seconds 12]
    python3 viewer/serve.py OUT_FOLDER

Nothing in it was recorded: a box room of splats with one corner marked as
hardly seen, a flat "speaker" video with a matte that shows its own frame number
as a pattern of squares, three coloured slides, two tones placed left and right
plus unplaced noise, captions, and two seats. The test uses the same scene, so
what it checks can also be looked at by eye.

Room coordinates are deliberately not the viewer's own: Z is up and one unit is
half a metre, to exercise the `frame` part of the scene file.

Needs numpy, Pillow and ffmpeg.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import splatpack  # noqa: E402

SH_C0 = 0.28209479177387814
UNIT = 0.5                     # metres in one room unit
FPS = 25
VIDEO_W, VIDEO_H = 256, 448    # one half of the video (colour | matte)
CODE_COLS, CODE_ROWS = 4, 3    # squares that spell the frame number
CODE_X0, CODE_Y0, CODE_CELL = 64, 116, 32
LAYER_HEIGHT = 1.8
SLIDE_COLOURS = [(200, 60, 50), (50, 170, 80), (60, 90, 210)]
WEAK_X, WEAK_Y = -1.0, 2.5     # the corner with x below and y below these was "hardly seen"


def quat_from_axes(u, v, n):
    """Unit quaternion (w x y z) of the rotation whose columns are u, v, n."""
    m = np.stack([u, v, n], 1)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return np.array(q)


def surface(origin, u, v, spacing, base, rng, checker=0.5):
    """Flat splats over the rectangle origin + a*u + b*v. Returns pos, scale, quat, rgb (metres, 0..1)."""
    origin, u, v = (np.array(a, float) for a in (origin, u, v))
    lu, lv = np.linalg.norm(u), np.linalg.norm(v)
    nu, nv = max(1, round(lu / spacing)), max(1, round(lv / spacing))
    a = (np.arange(nu) + 0.5) / nu
    b = (np.arange(nv) + 0.5) / nv
    aa, bb = np.meshgrid(a, b, indexing="ij")
    pos = origin + aa.reshape(-1, 1) * u + bb.reshape(-1, 1) * v
    uh, vh = u / lu, v / lv
    n = np.cross(uh, vh)
    q = quat_from_axes(uh, vh, n)
    count = len(pos)
    scale = np.tile([0.55 * lu / nu, 0.55 * lv / nv, 0.004], (count, 1))
    cell = (np.floor(aa.reshape(-1) * lu / checker) + np.floor(bb.reshape(-1) * lv / checker)) % 2
    rgb = np.array(base, float) / 255.0 * (0.72 + 0.28 * cell[:, None])
    rgb = np.clip(rgb + rng.normal(0, 0.015, rgb.shape), 0, 1)
    return pos, scale, np.tile(q, (count, 1)), rgb


def make_room(spacing, rng):
    """A box room 6 x 8 x 3 m with a lectern. Z up, metres."""
    parts = [
        surface([-3, 0, 0], [6, 0, 0], [0, 8, 0], spacing, (150, 140, 125), rng),            # floor
        surface([-3, 0, 3], [0, 8, 0], [6, 0, 0], spacing, (225, 225, 220), rng, 1.0),       # ceiling
        surface([-3, 8, 0], [6, 0, 0], [0, 0, 3], spacing, (110, 140, 190), rng),            # front wall (display)
        surface([3, 0, 0], [-6, 0, 0], [0, 0, 3], spacing, (110, 170, 120), rng),            # back wall
        surface([-3, 0, 0], [0, 8, 0], [0, 0, 3], spacing, (200, 120, 90), rng),             # left wall
        surface([3, 8, 0], [0, -8, 0], [0, 0, 3], spacing, (160, 110, 180), rng),            # right wall
    ]
    lx0, lx1, ly0, ly1, lz = -1.9, -1.3, 6.0, 6.4, 0.8                                      # lectern
    brown = (150, 100, 50)
    parts += [
        surface([lx0, ly0, 0], [lx1 - lx0, 0, 0], [0, 0, lz], spacing / 2, brown, rng, 0.2),
        surface([lx1, ly1, 0], [lx0 - lx1, 0, 0], [0, 0, lz], spacing / 2, brown, rng, 0.2),
        surface([lx0, ly1, 0], [0, ly0 - ly1, 0], [0, 0, lz], spacing / 2, brown, rng, 0.2),
        surface([lx1, ly0, 0], [0, ly1 - ly0, 0], [0, 0, lz], spacing / 2, brown, rng, 0.2),
        surface([lx0, ly0, lz], [lx1 - lx0, 0, 0], [0, ly1 - ly0, 0], spacing / 2, (170, 120, 70), rng, 0.2),
    ]
    pos = np.concatenate([p[0] for p in parts])
    scale = np.concatenate([p[1] for p in parts])
    quat = np.concatenate([p[2] for p in parts])
    rgb = np.concatenate([p[3] for p in parts])
    seen = rng.integers(6, 31, len(pos)).astype(np.float32)
    weak = (pos[:, 0] < WEAK_X) & (pos[:, 1] < WEAK_Y)
    seen[weak] = rng.integers(0, 2, int(weak.sum()))
    return pos, scale, quat, rgb, seen


def write_ply(path, pos, scale, quat, rgb, seen, opacity=0.97, seen_name="seen"):
    """The standard 3D Gaussian splat PLY, with a per-splat camera count added."""
    names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + ["f_rest_%d" % i for i in range(9)]
             + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", seen_name])
    rec = np.zeros(len(pos), dtype=[(n, "<f4") for n in names])
    rec["x"], rec["y"], rec["z"] = pos.T
    for i in range(3):
        rec["f_dc_%d" % i] = (rgb[:, i] - 0.5) / SH_C0
        rec["scale_%d" % i] = np.log(scale[:, i])
    rec["opacity"] = math.log(opacity / (1 - opacity))
    for i in range(4):
        rec["rot_%d" % i] = quat[:, i]
    rec[seen_name] = seen
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(rec)).encode())
        f.write("".join("property float %s\n" % n for n in names).encode())
        f.write(b"end_header\n")
        rec.tofile(f)


def figure_frame(k):
    """Frame k of the flat 'speaker': colour on the left, matte on the right. Its number is spelt in squares."""
    yy, xx = np.mgrid[0:VIDEO_H, 0:VIDEO_W].astype(np.float32)
    d_head = np.hypot(xx - 128, yy - 60) - 40
    cx, cy, hx, hy, r = 128.0, 300.0, 80.0, 192.0, 24.0
    qx, qy = np.abs(xx - cx) - hx + r, np.abs(yy - cy) - hy + r
    d_body = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    matte = np.clip(0.5 - np.minimum(d_head, d_body) / 2.0, 0, 1)
    colour = np.zeros((VIDEO_H, VIDEO_W, 3), np.float32)
    colour[:] = (40, 70, 130)
    colour[d_head < 1] = (220, 180, 150)
    bits = [1, 0] + [(k >> (9 - i)) & 1 for i in range(10)]      # white, black, then 10 bits, high bit first
    for i, bit in enumerate(bits):
        row, col = divmod(i, CODE_COLS)
        x0, y0 = CODE_X0 + col * CODE_CELL, CODE_Y0 + row * CODE_CELL
        colour[y0:y0 + CODE_CELL, x0:x0 + CODE_CELL] = 235 if bit else 20
    colour = np.clip(colour, 0, 255).astype(np.uint8)
    matte = np.clip(matte * 255, 0, 255).astype(np.uint8)
    return colour, matte


def write_video(path, frames, codec):
    """codec: "h264" or "vp9" (colour left, matte right), or "vp9-alpha" (a WebM with its own transparency)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is needed to make the test video")
    alpha = codec == "vp9-alpha"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba" if alpha else "rgb24",
           "-s", "%dx%d" % (VIDEO_W if alpha else VIDEO_W * 2, VIDEO_H), "-r", str(FPS), "-i", "-", "-an", "-threads", "4"]
    if codec == "h264":
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-g", str(FPS),
                "-bf", "0", "-movflags", "+faststart"]
    else:
        cmd += ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-pix_fmt", "yuva420p" if alpha else "yuv420p",
                "-g", str(FPS), "-deadline", "realtime", "-cpu-used", "7", "-auto-alt-ref", "0"]
    cmd.append(path)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(frames):
        colour, matte = figure_frame(k)
        if alpha:
            p.stdin.write(np.dstack([colour, matte]).tobytes())
        else:
            p.stdin.write(np.hstack([colour, np.repeat(matte[:, :, None], 3, 2)]).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed writing %s" % path)


def write_wav(path, samples, rate=48000):
    data = np.clip(np.rint(samples * 32767), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def write_slides(folder):
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(folder, exist_ok=True)
    names = []
    for i, colour in enumerate(SLIDE_COLOURS):
        im = Image.new("RGB", (640, 360), colour)
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default(size=170)
        except TypeError:          # older Pillow: small fixed font
            font = ImageFont.load_default()
        d.text((320, 180), str(i + 1), fill=(255, 255, 255), font=font, anchor="mm")
        name = "slide-%02d.png" % (i + 1)
        im.save(os.path.join(folder, name))
        names.append("slides/" + name)
    return names


VIDEO_NAMES = {"h264": "speaker.mp4", "vp9": "speaker.webm", "vp9-alpha": "speaker-alpha.webm"}


def build(out, seconds=12, spacing=0.08, codecs=("h264", "vp9", "vp9-alpha"), seed=1):
    """Write the scene into the folder `out`. Returns the facts a test needs.

    scene.json uses the H.264 video with the matte in its right half. scene-alpha.json is the
    same scene with the WebM that carries its own transparency."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    u = lambda p: [round(c / UNIT, 5) for c in p]      # metres -> room units

    pos, scale, quat, rgb, seen = make_room(spacing, rng)
    write_ply(os.path.join(out, "room.ply"), pos / UNIT, scale / UNIT, quat, rgb, seen)
    packed, total, _ = splatpack.pack(os.path.join(out, "room.ply"), os.path.join(out, "room.splat"))

    frames = int(seconds * FPS)
    videos = {}
    for codec in codecs:
        write_video(os.path.join(out, VIDEO_NAMES[codec]), frames, codec)
        videos[codec] = VIDEO_NAMES[codec]

    t = np.arange(int(seconds * 48000)) / 48000.0
    fade = np.clip(np.minimum(t, seconds - t) / 0.05, 0, 1)
    write_wav(os.path.join(out, "tone-left.wav"), 0.3 * np.sin(2 * np.pi * 440 * t) * fade)
    write_wav(os.path.join(out, "tone-right.wav"), 0.3 * np.sin(2 * np.pi * 660 * t) * fade)
    write_wav(os.path.join(out, "room-noise.wav"), 0.02 * rng.standard_normal(len(t)) * fade)

    slides = write_slides(os.path.join(out, "slides"))
    slide_times = [0.0, round(seconds / 3, 3), round(2 * seconds / 3, 3)]

    cues = [(0.5, 3.5, "Caption one: a made-up scene."), (4.5, 7.5, "Caption two."), (8.5, 11.5, "Caption three.")]
    cues = [c for c in cues if c[1] <= seconds]
    stamp = lambda s: "%02d:%02d:%06.3f" % (int(s // 3600), int(s % 3600 // 60), s % 60)
    with open(os.path.join(out, "captions.vtt"), "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for i, (a, b, text) in enumerate(cues):
            f.write("%d\n%s --> %s\n%s\n\n" % (i + 1, stamp(a), stamp(b), text))

    display = {"tl": (-0.6, 7.95, 2.375), "tr": (1.8, 7.95, 2.375), "br": (1.8, 7.95, 1.025), "bl": (-0.6, 7.95, 1.025)}
    seats = [
        {"id": "front", "label": "Front row", "eye": (-0.8, 4.2, 1.2), "facing": (0, 1, 0),
         "note": "near the made-up camera"},
        {"id": "back", "label": "Back right", "eye": (2.0, 1.2, 1.25), "look_at": (0.6, 7.95, 1.7),
         "note": "far from the made-up camera"},
    ]
    scene = {
        "k3d_scene": 1,
        "title": "Made-up test scene",
        "note": "Nothing here was recorded. It exists to try the viewer and to test it.",
        "frame": {"up": [0, 0, 1], "metres_per_unit": UNIT},
        "time": {"start": 0, "end": seconds},
        "room": {"splats": "room.ply", "compact": "room.splat", "compact_seen": "room.seen",
                 "seen_property": "seen", "seen_faint_below": 2, "seen_solid_from": 4, "camera_positions": 30},
        "seats": [dict(s, eye=u(s["eye"]), **({"look_at": u(s["look_at"])} if "look_at" in s else {}),
                       reach=0.8 / UNIT) for s in seats],
        "layers": [{
            "id": "speaker", "label": "Speaker", "video": videos.get("h264") or videos["vp9"], "matte": "right",
            "offset": 0, "rate": 1,
            "track": [{"t": seconds / 3, "foot": u((-1.6, 6.6, 0)), "height": LAYER_HEIGHT / UNIT},
                      {"t": 2 * seconds / 3, "foot": u((-1.2, 6.6, 0)), "height": LAYER_HEIGHT / UNIT}],
            "recorded_from": u((0.0, 2.0, 1.5)), "turn": "seat",
        }],
        "displays": [{
            "id": "screen", "label": "Wall display",
            "corners": [u(display[k]) for k in ("tl", "tr", "br", "bl")],
            "slides": [{"t": slide_times[i], "image": slides[i]} for i in range(3)],
            "clear": 0.06 / UNIT,
        }],
        "audio": {"stems": [
            {"id": "tone-left", "label": "Left tone", "src": "tone-left.wav", "pos": u((-2.5, 7.5, 1.5))},
            {"id": "tone-right", "label": "Right tone", "src": "tone-right.wav", "pos": u((2.5, 7.5, 1.5))},
            {"id": "room", "label": "Room noise", "src": "room-noise.wav", "pos": None},
        ]},
        "captions": {"src": "captions.vtt", "note": "written by hand for the test."},
    }
    with open(os.path.join(out, "scene.json"), "w", encoding="utf-8") as f:
        json.dump(scene, f, indent=1)
    if "vp9-alpha" in videos:
        scene["title"] = "Made-up test scene (video with its own transparency)"
        scene["listed"] = False            # not offered on the start page; open it with ?scene=
        scene["layers"][0].update(video=videos["vp9-alpha"], matte="alpha")
        # The same place for the speaker, this time given as the camera that "recorded" it:
        # a level camera at `recorded_from`, and the window of its picture that the video holds.
        layer = scene["layers"][0]
        cam, foot = np.array((0.0, 2.0, 1.5)), np.array((-1.6, 6.6, 0.0))
        dist = float(np.hypot(*(foot - cam)[:2]))
        z = np.array([(foot - cam)[0] / dist, (foot - cam)[1] / dist, 0.0])
        y = np.array([0.0, 0.0, -1.0])
        focal, size = 1200.0, (1920, 1080)
        h = LAYER_HEIGHT / dist * focal
        w = h * VIDEO_W / VIDEO_H
        for key in ("track", "recorded_from"):
            del layer[key]
        layer["view"] = {
            "position": u(cam), "rotation": [np.cross(y, z).tolist(), y.tolist(), z.tolist()],
            "focal": focal, "size": list(size), "distance": dist / UNIT,
            "crop": [size[0] / 2 - w / 2, size[1] / 2 + (cam[2] - foot[2]) / dist * focal - h, w, h],
        }
        with open(os.path.join(out, "scene-alpha.json"), "w", encoding="utf-8") as f:
            json.dump(scene, f, indent=1)

    facts = {
        "seconds": seconds, "fps": FPS, "splats": int(total), "packed": int(packed),
        "videos": videos, "slide_colours": SLIDE_COLOURS, "slide_times": slide_times, "cues": cues,
        "seats": [s["id"] for s in seats],
        # where the squares are, as fractions of the layer picture (x from its left, y from its top)
        "code": {"cols": CODE_COLS, "rows": CODE_ROWS, "x0": CODE_X0 / VIDEO_W, "y0": CODE_Y0 / VIDEO_H,
                 "cell_x": CODE_CELL / VIDEO_W, "cell_y": CODE_CELL / VIDEO_H},
        "body_colour": (40, 70, 130), "lectern_colour": (150, 100, 50),
        "weak_share": float(np.mean(seen < 2)),
    }
    with open(os.path.join(out, "demo-facts.json"), "w", encoding="utf-8") as f:
        json.dump(facts, f, indent=1)
    return facts


def main():
    ap = argparse.ArgumentParser(description="Make a small made-up scene for the viewer.")
    ap.add_argument("out", help="folder to write (created if missing)")
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--spacing", type=float, default=0.08, help="distance between splats on the walls, metres")
    args = ap.parse_args()
    facts = build(args.out, args.seconds, args.spacing)
    print("Wrote %s: %d splats, %d s of video and sound, 3 slides, 2 seats." % (args.out, facts["splats"], args.seconds))
    print("Show it with:  python3 %s %s" % (os.path.join(HERE, "serve.py"), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
