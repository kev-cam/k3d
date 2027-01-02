#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test of evsplat.py on a small made-up room of known splats.

The room (floor, three walls, a pillar) is built from splats whose positions and
colours are known. It is rendered from known cameras with evsplat's own
renderer: six camera positions with four pictures each, in three groups with
different exposure and colour cast, one group through a lens with distortion.
A "display" on the back wall is masked in every picture and a "person" is
painted into half of them under a mask. Pictures from two more camera positions
are held out.

Checked: the file readers and writers and the camera arithmetic (no GPU
needed); moving a room into another space and tidying it (display surface, haze
in front of a lens, unbacked splats), looked at with the processor's renderer;
the gradients of the renderer against finite differences; the support count
against plain geometry; training (held-out views, recovered colour
corrections, nothing masked leaks into the room, support of the trained room);
training in turns with checkpoints, and cameras corrected by the training;
export and the command line.

Without a usable GPU the GPU part is skipped, with the reason.

    python3 tests/test_evsplat.py [--keep DIR]
"""

import re
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(os.path.dirname(HERE), "evsplat.py")
sys.path.insert(0, os.path.dirname(HERE))
import evsplat  # noqa: E402

FAILS = []


def check(ok, what, detail=""):
    print(("PASS  " if ok else "FAIL  ") + what + ("  [" + detail + "]" if detail else ""), flush=True)
    if not ok:
        FAILS.append(what)


# ---- the made-up room ------------------------------------------------------

W, H, FOV = 320, 240, 70.0
F = 0.5 * W / math.tan(math.radians(FOV) / 2)
K0 = np.array([[F, 0, W / 2.0], [0, F, H / 2.0], [0, 0, 1.0]])
K1_DIST = 0.06
PILLAR = (np.array([2.6, 3.0, 0.0]), np.array([3.4, 3.4, 2.0]))
DISPLAY_X, DISPLAY_Z, BACK_Y = (3.9, 5.3), (1.1, 2.1), 5.0
GAINS = {"a": (1.0, 1.0, 1.0), "b": (0.78, 0.70, 0.62), "c": (1.05, 1.12, 1.22)}
TRAIN_POS = [(1.0, 1.0, 1.5), (1.8, 1.3, 1.4), (2.6, 0.9, 1.6), (3.4, 1.2, 1.5), (4.2, 1.0, 1.4), (5.0, 1.3, 1.6)]
TRAIN_GROUP = ["a", "a", "b", "b", "c", "c"]
HOLD_POS = [(2.2, 1.1, 1.5), (3.8, 1.1, 1.5)]
HOLD_GROUP = ["b", "c"]
UP = (0.0, 0.0, 1.0)
QUAT = {"z": (1.0, 0.0, 0.0, 0.0), "y": (math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0),
        "x": (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)}
BASE = [(0.55, 0.45, 0.35), (0.70, 0.68, 0.60), (0.50, 0.60, 0.65), (0.62, 0.50, 0.55), (0.30, 0.35, 0.60)]


def make_room(rng):
    """Known splats: positions, colours, and flat discs lying in their surface."""
    s = 0.1
    g = lambda a, b: np.arange(a + s / 2, b, s)
    parts = []

    def add(axis, fixed, u, v, surface, normal):
        uu, vv = np.meshgrid(u, v, indexing="ij")
        p = np.zeros(uu.shape + (3,))
        others = [k for k in range(3) if k != axis]
        p[..., axis] = fixed
        p[..., others[0]], p[..., others[1]] = uu, vv
        parts.append((p.reshape(-1, 3), surface, normal))

    add(2, 0.0, g(0, 6), g(0, 5), 0, "z")                    # floor
    add(1, BACK_Y, g(0, 6), g(0, 3), 1, "y")                 # back wall
    add(0, 0.0, g(0, 5), g(0, 3), 2, "x")                    # left wall
    add(0, 6.0, g(0, 5), g(0, 3), 3, "x")                    # right wall
    lo, hi = PILLAR
    add(1, lo[1], g(lo[0], hi[0]), g(0, hi[2]), 4, "y")      # pillar: front, back, sides, top
    add(1, hi[1], g(lo[0], hi[0]), g(0, hi[2]), 4, "y")
    add(0, lo[0], g(lo[1], hi[1]), g(0, hi[2]), 4, "x")
    add(0, hi[0], g(lo[1], hi[1]), g(0, hi[2]), 4, "x")
    add(2, hi[2], g(lo[0], hi[0]), g(lo[1], hi[1]), 4, "z")
    means, cols, quats = [], [], []
    for p, surface, normal in parts:
        base = np.array(BASE[surface])
        a, b = [k for k in range(3) if k != "xyz".index(normal)]
        checker = ((np.floor(p[:, a] / 0.5) + np.floor(p[:, b] / 0.5)) % 2) * 0.22 + 0.78
        wave = 0.07 * np.stack([np.sin(2.1 * p[:, a] + 1.3 * p[:, b]), np.sin(1.7 * p[:, b] + 0.5),
                                np.cos(1.9 * p[:, a] - 0.8 * p[:, b])], axis=1)
        c = base[None] * checker[:, None] + wave + rng.uniform(-0.03, 0.03, size=(len(p), 3))
        means.append(p)
        cols.append(np.clip(c, 0.05, 0.75))
        quats.append(np.tile(QUAT[normal], (len(p), 1)))
    means, cols, quats = np.concatenate(means), np.concatenate(cols), np.concatenate(quats)
    n = len(means)
    model = {"means": means.astype(np.float32),
             "scales": np.log(np.tile([0.065, 0.065, 0.004], (n, 1))).astype(np.float32),
             "quats": quats.astype(np.float32),
             "opacities": np.full(n, math.log(0.97 / 0.03), np.float32),
             "sh0": ((cols - 0.5) / evsplat.C0).astype(np.float32),
             "shN": np.zeros((n, 0, 3), np.float32),
             "support": np.ones(n, np.uint8), "nviews": np.zeros(n, np.int32),
             "meta": {"sh_degree": 0, "scene_scale": 1.0, "up": list(UP), "cameras": [],
                      "appearance": {"groups": {}, "images": {}}}}
    return model, cols


def rot_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def make_cameras(rng):
    cams = []
    for p, (pos, grp) in enumerate(zip(TRAIN_POS, TRAIN_GROUP)):
        for pan in (-1.5, -0.5, 0.5, 1.5):
            c = np.array(pos) + rng.uniform(-0.005, 0.005, 3)       # a tripod head is not a point
            target = np.array([pos[0] + pan, BACK_Y, 1.3 + rng.uniform(-0.1, 0.1)])
            R, t = evsplat.look_at_pose(c, target - c, UP)
            cams.append({"name": "%s/t%03d.png" % (grp, len(cams)), "group": grp, "R": R, "t": t, "center": c,
                         "position": p, "train": True})
    for p, (pos, grp) in enumerate(zip(HOLD_POS, HOLD_GROUP)):
        for pan in (-0.7, 0.7):
            c = np.array(pos)
            target = np.array([pos[0] + pan, BACK_Y, 1.3])
            R, t = evsplat.look_at_pose(c, target - c, UP)
            cams.append({"name": "%s/h%03d.png" % (grp, len(cams)), "group": grp, "R": R, "t": t, "center": c,
                         "position": -1, "train": False})
    return cams


def project(K, R, t, pts):
    pc = pts @ R.T + t
    z = pc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return K[0, 0] * pc[:, 0] / zs + K[0, 2], K[1, 1] * pc[:, 1] / zs + K[1, 2], z


def distort(img, k1, order):
    """Picture through a lens with radial distortion k1 (same K), from the pinhole picture."""
    from scipy import ndimage
    v, u = np.mgrid[0:H, 0:W]
    xd, yd = (u + 0.5 - K0[0, 2]) / F, (v + 0.5 - K0[1, 2]) / F
    xu, yu = xd.copy(), yd.copy()
    for _ in range(30):
        r2 = xu * xu + yu * yu
        xu, yu = xd / (1 + k1 * r2), yd / (1 + k1 * r2)
    su, sv = F * xu + K0[0, 2] - 0.5, F * yu + K0[1, 2] - 0.5
    if img.ndim == 2:
        return ndimage.map_coordinates(img.astype(np.float64), [sv, su], order=order, mode="nearest")
    return np.stack([ndimage.map_coordinates(img[..., c].astype(np.float64), [sv, su], order=order, mode="nearest")
                     for c in range(img.shape[2])], axis=-1)


def write_colmap_text(folder, cams, pts, cols):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "cameras.txt"), "w") as f:
        f.write("# Camera list\n1 PINHOLE %d %d %.6f %.6f %.3f %.3f\n" % (W, H, F, F, W / 2, H / 2))
        f.write("2 SIMPLE_RADIAL %d %d %.6f %.3f %.3f %.5f\n" % (W, H, F, W / 2, H / 2, K1_DIST))
    with open(os.path.join(folder, "images.txt"), "w") as f:
        f.write("# Image list with two lines of data per image\n")
        for i, c in enumerate(cams):
            q = rot_to_quat(c["R"])
            f.write("%d %.12f %.12f %.12f %.12f %.9f %.9f %.9f %d %s\n\n"
                    % (i + 1, q[0], q[1], q[2], q[3], c["t"][0], c["t"][1], c["t"][2],
                       2 if c["group"] == "c" else 1, c["name"]))
    with open(os.path.join(folder, "points3D.txt"), "w") as f:
        f.write("# 3D point list\n")
        for i, (p, c) in enumerate(zip(pts, cols)):
            f.write("%d %.6f %.6f %.6f %d %d %d 0.5 1 0\n" % (i + 1, p[0], p[1], p[2], c[0], c[1], c[2]))


def write_colmap_bin(folder, cams_by_id, imgs, pts, cols):
    os.makedirs(folder, exist_ok=True)
    ids = {name: i for i, (name, _) in evsplat._MODELS.items()}
    with open(os.path.join(folder, "cameras.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(cams_by_id)))
        for cid, c in cams_by_id.items():
            f.write(struct.pack("<iiQQ", cid, ids[c["model"]], c["width"], c["height"]))
            f.write(struct.pack("<%dd" % len(c["params"]), *c["params"]))
    with open(os.path.join(folder, "images.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(imgs)))
        for im in imgs:
            f.write(struct.pack("<i4d3di", im["id"], *im["q"], *im["t"], im["camera"]))
            f.write(im["name"].encode() + b"\x00")
            f.write(struct.pack("<Q", 2))
            f.write(struct.pack("<ddq", 1.0, 2.0, -1) * 2)
    with open(os.path.join(folder, "points3D.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for i, (p, c) in enumerate(zip(pts, cols)):
            f.write(struct.pack("<Q3d3BdQ", i + 1, p[0], p[1], p[2], int(c[0]), int(c[1]), int(c[2]), 0.5, 1))
            f.write(struct.pack("<ii", 1, 0))


def segment_hits_box(c, pts, lo, hi, eps=0.01):
    """Does the straight line from c to each point pass through the box before reaching the point?"""
    d = pts - c[None]
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    t1, t2 = (lo[None] - c[None]) / d, (hi[None] - c[None]) / d
    tmin, tmax = np.minimum(t1, t2).max(axis=1), np.maximum(t1, t2).min(axis=1)
    return (tmax >= np.maximum(tmin, 0.0)) & (tmin < 1.0 - eps)


def geometric_support(pts, radius, views, labels, mask_margin=24, box_margin=0.13):
    """Plain geometry: bounds on the number of camera positions that see each splat.

    lower counts a position only when the splat is wholly in a picture: its centre is inside the
    frame by the splat's own size, well inside the unmasked area, and well clear of the pillar's
    outline. upper counts it when any of the splat could be in a picture. Where the two agree
    the answer is known for certain."""
    from scipy import ndimage
    lo, hi = PILLAR
    on_pillar = np.all(pts >= lo - 1e-3, axis=1) & np.all(pts <= hi + 1e-3, axis=1)
    # The pillar's own splats: one on a face is seen for certain from the outer side of that face
    # (not nearly edge-on), and hidden for certain only when the line of sight goes through the
    # pillar's core. A splat is a disc 0.2 m across, so near an edge part of it sticks out.
    normal = np.zeros_like(pts)
    for axis, side, sign in ((1, lo, -1), (1, hi, 1), (0, lo, -1), (0, hi, 1), (2, hi, 1)):
        normal[on_pillar & (np.abs(pts[:, axis] - side[axis]) < 1e-3), axis] = sign
    sure = np.zeros((len(pts), max(labels) + 1), bool)
    maybe = np.zeros_like(sure)
    for v, lab in zip(views, labels):
        u, w_, z = project(v["K"], v["R"], v["t"], pts)
        r = 3 * radius * v["K"][0, 0] / np.maximum(z, 0.1) + 2
        front = z > 0.1
        in_sure = front & (u >= r) & (u < v["w"] - r) & (w_ >= r) & (w_ < v["h"] - r)
        in_maybe = front & (u >= -r) & (u < v["w"] + r) & (w_ >= -r) & (w_ < v["h"] + r)
        ui = np.clip(np.floor(u), 0, v["w"] - 1).astype(int)
        vi = np.clip(np.floor(w_), 0, v["h"] - 1).astype(int)
        keep = v["keep"] if v["keep"] is not None else np.ones((v["h"], v["w"]), bool)
        keep_sure = ndimage.binary_erosion(keep, iterations=mask_margin)
        keep_maybe = ndimage.binary_dilation(keep, iterations=mask_margin)
        to_cam = v["center"][None] - pts
        facing = (to_cam * normal).sum(axis=1) / np.linalg.norm(to_cam, axis=1)
        hid_maybe = np.where(on_pillar, facing < 0.05, segment_hits_box(v["center"], pts, lo - box_margin, hi + box_margin))
        hid_sure = np.where(on_pillar, segment_hits_box(v["center"], pts, lo + 0.1, hi - 0.1),
                            segment_hits_box(v["center"], pts, lo + box_margin, hi - box_margin))
        sure[:, lab] |= in_sure & keep_sure[vi, ui] & ~hid_maybe
        maybe[:, lab] |= in_maybe & keep_maybe[vi, ui] & ~hid_sure
    # The tool's rule for "distinct": positions less than three degrees apart, seen from the splat,
    # count once. Worked out here on its own, at a little under and a little over three degrees.
    centers = [np.mean([v["center"] for v, l in zip(views, labels) if l == k], axis=0) for k in range(sure.shape[1])]
    counts = [count_directions(pts, seen, centers, a) for seen in (sure, maybe) for a in (2.8, 3.2)]
    return np.min(counts, axis=0), np.max(counts, axis=0)


def count_directions(pts, seen, centers, angle_deg):
    """For each point: the positions that see it, taken in order, counting one only when it is
    at least angle_deg away (seen from the point) from every position already counted."""
    cos_thr = math.cos(math.radians(angle_deg))
    counted, count = [], np.zeros(len(pts), int)
    for j, c in enumerate(centers):
        d = np.asarray(c)[None] - pts
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        new = seen[:, j].copy()
        for d0, used in counted:
            new &= ~(used & ((d0 * d).sum(axis=1) >= cos_thr))
        counted.append((d, new))
        count += new
    return count


# ---- checks that need no GPU ----------------------------------------------

def test_plain(tmp):
    rng = np.random.default_rng(1)
    # camera arithmetic
    pos, target = np.array([1.0, 2.0, 1.5]), np.array([4.0, 6.0, 1.0])
    R, t = evsplat.look_at_pose(pos, target - pos, UP)
    u, v, z = project(K0, R, t, np.stack([target, target + [0, 0, 0.5], pos + 0.0]))
    check(abs(u[0] - W / 2) < 1e-6 and abs(v[0] - H / 2) < 1e-6 and z[0] > 0 and v[1] < v[0]
          and abs(np.linalg.det(R) - 1) < 1e-9 and np.allclose(-R.T @ t, pos),
          "camera from position and direction: target lands in the middle, up is up")
    q = rot_to_quat(R)
    check(np.allclose(evsplat.quat_to_rot(q), R, atol=1e-9), "quaternion to rotation matches")
    check(abs(evsplat.lens_to_focal_px(1920, fov=90) - 960) < 1e-6
          and abs(evsplat.lens_to_focal_px(1920, focal_mm=18, sensor_mm=36) - 960) < 1e-6,
          "lens: 90 degrees and 18 mm on a 36 mm sensor both give 960 pixels at 1920 wide")
    check(evsplat.group_of("ev1/cam2/f0001.jpg") == "ev1" and evsplat.group_of("00214_0031.jpg") == "00214"
          and evsplat.group_of("x/y_12.jpg", r"(y)_\d+") == "y", "pictures are grouped by folder, prefix or pattern")
    names = ["a/%02d.png" % i for i in range(16)]
    check(evsplat.pick_holdout(names, "every:8") == [4, 12] and evsplat.pick_holdout(names, "match:0[12]") == [1, 2]
          and evsplat.pick_holdout(names, "none") == [], "holdout rules pick the expected pictures")

    # COLMAP text and binary say the same
    cams = make_cameras(rng)
    pts = rng.uniform(0, 5, size=(50, 3))
    cols = rng.integers(0, 255, size=(50, 3))
    write_colmap_text(os.path.join(tmp, "txt"), cams, pts, cols)
    ct, it, (xt, rt) = evsplat.read_colmap(os.path.join(tmp, "txt"))
    by_name = {im["name"]: im for im in it}
    ok = len(it) == len(cams) and len(ct) == 2 and ct[2]["model"] == "SIMPLE_RADIAL" and len(xt) == 50
    for c in cams:
        im = by_name[c["name"]]
        ok = ok and np.allclose(evsplat.quat_to_rot(im["q"]), c["R"], atol=1e-8) and np.allclose(im["t"], c["t"], atol=1e-8)
    check(ok and np.allclose(xt, pts, atol=1e-5) and np.array_equal(rt, cols), "COLMAP text model read back")
    write_colmap_bin(os.path.join(tmp, "bin"), ct, it, xt, rt)
    cb, ib, (xb, rb) = evsplat.read_colmap(os.path.join(tmp, "bin"))
    same = cb == ct and len(ib) == len(it) and np.array_equal(xb, xt) and np.array_equal(rb, rt)
    for a, b in zip(ib, it):
        same = same and a["name"] == b["name"] and np.allclose(a["q"], b["q"]) and np.allclose(a["t"], b["t"]) \
            and a["camera"] == b["camera"]
    check(same, "COLMAP binary model reads the same as the text model")
    K, d, kind = evsplat.camera_intrinsics(ct[2])
    check(kind == "opencv" and abs(d[0] - K1_DIST) < 1e-9 and abs(K[0, 0] - F) < 1e-5
          and evsplat.camera_intrinsics(ct[1])[2] == "pinhole", "lens models are recognised")

    # splat files
    n = 500
    m = {"means": rng.normal(size=(n, 3)).astype(np.float32), "scales": rng.normal(-3, 0.5, (n, 3)).astype(np.float32),
         "quats": rng.normal(size=(n, 4)).astype(np.float32), "opacities": rng.normal(size=n).astype(np.float32),
         "sh0": rng.normal(size=(n, 3)).astype(np.float32), "shN": rng.normal(size=(n, 3, 3)).astype(np.float32),
         "support": rng.integers(0, 7, n).astype(np.uint8), "nviews": np.zeros(n, np.int32),
         "meta": {"sh_degree": 1, "angle_deg": 3.0, "min_frac": 0.1}}
    ply = os.path.join(tmp, "m.ply")
    evsplat.export_model(m, ply=ply, splat=os.path.join(tmp, "m.splat"), log=lambda *_: None)
    head = open(ply, "rb").read(2000).split(b"end_header\n")[0].decode()
    props = [l.split()[-1] for l in head.splitlines() if l.startswith("property")]
    check(props == evsplat.ply_properties(9) and "element vertex %d" % n in head
          and os.path.getsize(ply) == len(head) + len("end_header\n") + n * 4 * len(props),
          "PLY has the standard properties and size")
    back = evsplat.read_ply(ply)
    check(all(np.array_equal(back[k], m[k]) for k in ("means", "scales", "quats", "opacities", "sh0", "shN"))
          and back["meta"]["sh_degree"] == 1, "PLY read back is identical")
    ply2 = os.path.join(tmp, "m2.ply")
    evsplat.export_model(m, ply=ply2, support_property="support", log=lambda *_: None)
    check(np.array_equal(evsplat.read_ply(ply2)["support"], m["support"]), "PLY with the support property reads back")
    side = np.fromfile(os.path.join(tmp, "m.support.u8"), np.uint8)
    rec = np.fromfile(os.path.join(tmp, "m.splat"), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
    check(np.array_equal(side, m["support"]) and len(rec) == n and np.allclose(rec["p"], m["means"])
          and np.allclose(rec["s"], np.exp(m["scales"]), rtol=1e-6)
          and np.array_equal(rec["c"][:, 3], np.rint(255 / (1 + np.exp(-m["opacities"]))).astype(np.uint8)),
          "compact file: 32 bytes a splat, side file of support in the same order")
    cov = json.load(open(os.path.join(tmp, "m.coverage.json")))
    check(cov["splats"] == n and sum(cov["splats_by_support"].values()) == n
          and sum(c[3] for c in cov["grid"]["cells"]) == n
          and abs(sum(cov["surface_share_by_support"].values()) - 1) < 1e-6, "coverage summary adds up")

    # lens distortion is removed on loading (needs OpenCV and Pillow)
    try:
        import cv2  # noqa: F401
        from PIL import Image
    except ImportError as e:
        print("SKIP  undistortion check: %s" % e)
        return
    v, u = np.mgrid[0:H, 0:W]
    pattern = 127 + 100 * np.sin(2 * math.pi * (u + 0.5) / 32) * np.cos(2 * math.pi * (v + 0.5) / 40)
    d = distort(pattern, K1_DIST, 1)
    os.makedirs(os.path.join(tmp, "und", "c"), exist_ok=True)
    Image.fromarray(np.repeat(np.clip(np.rint(d), 0, 255).astype(np.uint8)[..., None], 3, axis=2)).save(
        os.path.join(tmp, "und", "c", "p.png"))
    view = {"name": "c/p.png", "K_cam": K0.copy(), "dist": [K1_DIST, 0, 0, 0], "kind": "opencv", "cam_w": W, "cam_h": H,
            "has_mask": False}
    evsplat._load_view(view, os.path.join(tmp, "und"), None, None, "white", 0)
    keep = view["keep"]
    err = np.abs(view["image"][..., 0].astype(float) - pattern)[keep]
    shifted = np.abs(np.roll(view["image"][..., 0], 1, axis=1).astype(float) - pattern)[keep]
    check(err.mean() < 2.0 and shifted.mean() > 10 * err.mean() and 0.6 < keep.mean() < 0.99,
          "lens distortion removed to well under a pixel",
          "mean error %.2f grey levels, %.1f if one pixel off; %.0f%% of the picture valid"
          % (err.mean(), shifted.mean(), 100 * keep.mean()))


def test_sixteen_bits(tmp):
    """A dark wall with steps that 8 bits cannot hold, beside a bright display, as a 16-bit TIFF next to an 8-bit view."""
    try:
        import cv2
        from PIL import Image
    except ImportError as e:
        print("SKIP  16-bit pictures: %s" % e)
        return
    d = os.path.join(tmp, "deep")
    os.makedirs(d)
    w, h = 320, 200
    deep = np.zeros((h, w, 3), np.uint16)
    deep[:, :160] = np.array([60000, 50000, 40000])                # red, green, blue differ, so a swap would show
    for k in range(8):
        deep[:, 160 + 20 * k:180 + 20 * k] = 900 + 30 * k + np.array([0, 300, 600])
    cv2.imwrite(os.path.join(d, "a.tif"), deep[:, :, ::-1])
    view8 = np.minimum(deep // 257 * 3, 255).astype(np.uint8)      # the brightened view that the solve works on
    Image.fromarray(view8).save(os.path.join(d, "a.view.png"))
    Image.fromarray(view8).save(os.path.join(d, "b.png"))
    cv2.imwrite(os.path.join(d, "c.tif"), deep[:, :300, ::-1])     # not the same framing: must not be used
    Image.fromarray(view8).save(os.path.join(d, "c.png"))

    def load(name, width=None, dist=None):
        v = {"name": name, "K_cam": np.array([[300.0, 0, 160], [0, 300.0, 100], [0, 0, 1]]), "cam_w": w, "cam_h": h,
             "kind": "opencv" if dist else "pinhole", "dist": dist or [0, 0, 0, 0]}
        assert evsplat._load_view(v, d, None, width, "white", 0)
        return v
    a, b, c = load("a.view.png"), load("b.png"), load("c.png")
    check(a["image"].dtype == np.uint16 and np.array_equal(a["image"], deep), "the 16-bit file beside a picture is used, every value as it is in the file")
    check(b["image"].dtype == np.uint8 and np.array_equal(b["image"], view8) and np.array_equal(c["image"], view8) and "deep_unused" in c,
          "without one, or when it shows another framing, the picture itself is used")
    half, bent = load("a.view.png", width=160), load("a.view.png", dist=[0.05, 0, 0, 0])
    steps = [int(np.median(x[40:60, int((170 + 20 * k) * x.shape[1] / w), 0])) for x in (half["image"],) for k in range(8)]
    check(half["image"].shape == (100, 160, 3) and abs(half["K"][0, 0] - 150) < 1e-6 and steps == [900 + 30 * k for k in range(8)]
          and len({s // 257 for s in steps}) <= 2, "made smaller, it keeps steps in the dark that 8 bits lose",
          "%s; in 8 bits %s" % (steps, sorted({s // 257 for s in steps})))
    check(bent["image"].dtype == np.uint16 and len(np.unique(bent["image"][100, 200:300, 0])) >= 5, "it keeps them when the lens distortion is removed")
    check(evsplat._bytes(deep).dtype == np.uint8 and np.array_equal(evsplat._bytes(np.array([0, 257, 65535], np.uint16)), [0, 1, 255]),
          "where 8 bits are needed they are rounded from the 16")


def test_depths(tmp):
    """Estimated distances fitted to the solved points. The estimate itself (a learned model) is not
    tested here: a made-up one with a known error stands in for it."""
    rng = np.random.default_rng(5)
    # which picture shows which point, text and binary
    pts = rng.uniform(0, 5, size=(6, 3))
    shows = {"a/1.png": [1, 3, 5], "a/2.png": [2, 3], "b/1.png": []}
    for kind in ("trk_txt", "trk_bin"):
        os.makedirs(os.path.join(tmp, kind), exist_ok=True)
    with open(os.path.join(tmp, "trk_txt", "images.txt"), "w") as f:
        for i, (n, ids) in enumerate(shows.items()):
            f.write("%d 1 0 0 0 0 0 0 1 %s\n%s\n" % (i + 1, n, " ".join("10.5 20.5 %d" % k for k in ids + [-1])))
    with open(os.path.join(tmp, "trk_txt", "points3D.txt"), "w") as f:
        for i, p in enumerate(pts):
            f.write("%d %.9f %.9f %.9f 9 9 9 0.5 1 0 2 0\n" % (i + 1, *p))
    with open(os.path.join(tmp, "trk_bin", "images.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(shows)))
        for i, (n, ids) in enumerate(shows.items()):
            f.write(struct.pack("<i7di", i + 1, 1, 0, 0, 0, 0, 0, 0, 1) + n.encode() + b"\x00" + struct.pack("<Q", len(ids) + 1))
            for k in ids + [-1]:
                f.write(struct.pack("<ddq", 10.5, 20.5, k))
    with open(os.path.join(tmp, "trk_bin", "points3D.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(pts)))
        for i, p in enumerate(pts):
            f.write(struct.pack("<Q3d3BdQ", i + 1, *p, 9, 9, 9, 0.5, 2) + struct.pack("<iiii", 1, 0, 2, 0))
    a, b = [evsplat.read_tracks(os.path.join(tmp, k)) for k in ("trk_txt", "trk_bin")]
    check(all(np.allclose(a[n], pts[np.array(ids, int) - 1], atol=1e-6) and np.allclose(b[n], a[n], atol=1e-6) for n, ids in shows.items()),
          "the solved points each picture shows are read from text and binary models")

    # a sloping floor and a wall; the estimate is off by an unknown scale and offset and bends by 10%
    v, u = np.mgrid[0:H, 0:W]
    z = np.where(v > 120, 3.0 * 120 / np.maximum(v - 60.0, 1.0), 6.0 + 0.004 * u)
    bend = 1 + 0.10 * np.sin(2 * math.pi * u / W) * np.cos(math.pi * v / H)
    rel = (1 / z * bend - 0.05) / 0.07
    k = 250
    uv = np.stack([rng.uniform(0, W, k), rng.uniform(0, H, k)], axis=1)
    zp = z[uv[:, 1].astype(int), uv[:, 0].astype(int)] * (1 + rng.normal(0, 0.01, k))
    zp[:20] *= rng.uniform(1.5, 3, 20)                       # a few wrong points
    got = evsplat.fit_disparity(rel, uv, zp)
    err = np.abs(got[0] * z - 1)
    check(got is not None and np.median(err) < 0.02 and np.percentile(err, 90) < 0.06 and got[1] < 0.06,
          "an estimated distance map is brought to the solve's scale, wrong points and a bend included",
          "median error %.1f%%, 90th percentile %.1f%%; it reported %.1f%% at points left out" % (100 * np.median(err), 100 * np.percentile(err, 90), 100 * got[1]))
    check(evsplat.fit_disparity(rel, uv[:8], zp[:8]) is None and evsplat.fit_disparity(rng.uniform(0, 1, rel.shape), uv, zp) is None,
          "no fit is claimed from eight points or from a map that is noise")
    cam = make_cameras(rng)[6]
    wall = (BACK_Y - cam["center"][1]) / ((np.stack([(u + 0.5 - K0[0, 2]) / F, (v + 0.5 - K0[1, 2]) / F, np.ones_like(u, float)], -1)) @ cam["R"])[..., 1]
    view = {"w": W, "h": H, "K": K0, "R": cam["R"], "t": cam["t"], "keep": u > 40, "image": np.stack([u % 256] * 3, -1).astype(np.uint8), "invz": 1 / wall}
    p, c = evsplat.points_from_depths([view], 500, rng)
    pu, _, _ = project(K0, cam["R"], cam["t"], p)
    check(len(p) == 500 and np.abs(p[:, 1] - BACK_Y).max() < 1e-6 and pu.min() > 40 and np.abs(pu - 0.5 - c[:, 0].astype(float)).max() % 256 < 1.01,
          "starting points from a distance map land on the wall it shows, none from masked pixels")
    hole = dict(view, invz=np.where(u < 200, 0.0, 1 / wall))
    p, _ = evsplat.points_from_depths([hole], 500, rng)
    pu, _, _ = project(K0, cam["R"], cam["t"], p)
    check(len(p) == 500 and np.isfinite(p).all() and pu.min() > 199.9, "no starting points where a distance map says nothing (0)")


def test_move_and_tidy(tmp):
    """Moving a room to another space and tidying it. No GPU; the pictures are drawn on the processor."""
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(11)
    room, _ = make_room(rng)
    cams = make_cameras(rng)
    n = len(room["means"])
    room["support"] = rng.integers(1, 6, n).astype(np.uint8)
    room["clear"] = np.full(n, 1.0, np.float32)
    room["meta"]["cameras"] = [{"name": c["name"], "w": W, "h": H, "role": "train", "K": K0.reshape(-1).tolist(),
                                "R": c["R"].reshape(-1).tolist(), "t": c["t"].tolist()} for c in cams]
    room["meta"]["near"] = 0.1

    # a similarity recovered from cameras known in both spaces, with a little noise in one of them
    R0, s0, t0 = Rotation.from_euler("xyz", [0.4, -1.1, 2.0]).as_matrix(), 0.14, np.array([3.0, -7.0, 2.0])
    ca = [c["center"] for c in cams]
    cb = [s0 * (R0 @ c) + t0 + rng.normal(0, 0.0005, 3) for c in ca]
    Rb = [Rotation.from_rotvec(rng.normal(0, 0.001, 3)).as_matrix() @ c["R"] @ R0.T for c in cams]
    R, s, t = evsplat.fit_similarity(ca, [c["R"] for c in cams], cb, Rb)
    off = np.linalg.norm([s * (R @ c) + t - (s0 * (R0 @ c) + t0) for c in ca], axis=1).max()
    check(abs(s / s0 - 1) < 5e-3 and off < 2e-3, "scale, rotation and shift between two solves recovered from shared cameras",
          "scale off by %.2f%%, cameras by %.1f mm at most" % (100 * abs(s / s0 - 1), 1000 * off))
    moved = evsplat.move_model(room, R0, s0, t0)
    path = os.path.join(tmp, "moved.npz")
    evsplat.save_model(path, moved)
    c = evsplat.camera_like(moved, cams[5]["name"])
    check(np.allclose(-c[1].T @ c[2], s0 * (R0 @ ca[5]) + t0, atol=1e-6)
          and np.allclose(moved["meta"]["up"], R0 @ np.array(UP), atol=1e-9)
          and np.allclose(evsplat.load_model(path)["means"], s0 * (room["means"] @ R0.T) + t0, atol=1e-4),
          "a moved room carries its cameras and its up direction along")

    # tidying: a smear over the display, a haze at a lens, splats hidden behind people
    corners = np.array([[DISPLAY_X[0], BACK_Y - 0.03, DISPLAY_Z[1]], [DISPLAY_X[1], BACK_Y - 0.03, DISPLAY_Z[1]],
                        [DISPLAY_X[1], BACK_Y - 0.03, DISPLAY_Z[0]], [DISPLAY_X[0], BACK_Y - 0.03, DISPLAY_Z[0]]])
    c0, right, down, into, w, h = evsplat.rectangle_axes(corners)
    check(np.allclose([w, h], [1.4, 1.0]) and np.allclose(into, [0, 1, 0]), "the display's corners give its axes: right, down, into the wall")
    centre = corners.mean(axis=0)
    add = {"smear over the display": (centre + rng.uniform([-0.6, -0.2, -0.4], [0.6, 0.0, 0.4], (40, 3)), 0.15, 3, 1.0),
           "smear from beside it": (np.array([[DISPLAY_X[0] - 0.1, BACK_Y - 0.1, 1.6]]), 0.30, 3, 1.0),
           "haze at a lens": (ca[0] + rng.normal(0, 0.05, (30, 3)), 0.05, 1, 1.0),
           "cloud behind people": (rng.uniform([0.5, 2.5, 0.5], [1.5, 3.0, 1.0], (50, 3)), 0.08, 1, 0.05)}
    dirty, first = dict(room), {}
    for label, (p, size, sup, clear) in add.items():
        k = len(p)
        first[label] = (len(dirty["means"]), k)
        more = {"means": p, "scales": np.full((k, 3), math.log(size)), "quats": np.tile([1.0, 0, 0, 0], (k, 1)), "opacities": np.full(k, 1.0),
                "sh0": np.full((k, 3), 1.5), "shN": np.zeros((k, 0, 3)), "support": np.full(k, sup), "nviews": np.zeros(k), "clear": np.full(k, clear)}
        for key, v in more.items():
            dirty[key] = np.concatenate([dirty[key], np.asarray(v).astype(dirty[key].dtype)])
    dirty["nviews"] = np.arange(len(dirty["means"]), dtype=np.int32)          # marks each splat, to find it again
    tidy, notes = evsplat.tidy_room(dirty, [corners], min_trust=0.1, clear_cameras=0.35, log=lambda *_: None)
    x_cut = float(np.median(room["means"][:, 0]))
    boxed, bnotes = evsplat.tidy_room(room, box=[x_cut, -99, -99, 99, 99, 99], log=lambda *_: None)
    beyond = int((room["means"][:, 0] < x_cut).sum())
    check(len(boxed["means"]) == n - beyond and beyond > 0 and boxed["means"][:, 0].min() >= x_cut and bnotes["box"][0] == x_cut
          and bnotes["removed"]["outside the box given"]["splats"] == beyond,
          "a box leaves out what lies beyond it and nothing else, and the notes say so", "%d of %d splats" % (beyond, n))
    ws = evsplat.parse_weights(["^far=0.3", "far_7=2"])
    check([evsplat.picture_weight(x, ws) for x in ("far_1.jpg", "far_7.jpg", "near_far.jpg", "near.jpg")] == [0.3, 2.0, 1.0, 1.0],
          "picture weights: the last pattern that fits decides, all others count 1")
    rounds = np.bincount(np.concatenate([evsplat.picture_order([0.3, 2.0, 1.0, 0.0], rng) for _ in range(2000)]), minlength=4) / 2000
    check(np.abs(rounds - [0.3, 2.0, 1.0, 0.0]).max() < 0.05 and sorted(evsplat.picture_order([1.0] * 5, rng)) == [0, 1, 2, 3, 4],
          "pictures come up in the training as often as their weights say", "0.3, 2, 1, 0 asked for, %s found" % rounds.round(2).tolist())
    left = set(tidy["nviews"][tidy["made"] < 0.5].tolist())
    kept = {label: sum((a + j) in left for j in range(k)) for label, (a, k) in first.items()}
    on_disp = (np.abs(room["means"][:, 1] - BACK_Y) < 1e-3) & (room["means"][:, 0] > DISPLAY_X[0]) & (room["means"][:, 0] < DISPLAY_X[1]) \
        & (room["means"][:, 2] > DISPLAY_Z[0]) & (room["means"][:, 2] < DISPLAY_Z[1])
    near_edge = (np.abs(room["means"][:, 1] - BACK_Y) < 1e-3) & ~on_disp & (room["means"][:, 0] > DISPLAY_X[0] - 0.3) & (room["means"][:, 0] < DISPLAY_X[1] + 0.3) \
        & (room["means"][:, 2] > DISPLAY_Z[0] - 0.3) & (room["means"][:, 2] < DISPLAY_Z[1] + 0.3)
    wall_left = np.mean([i in left for i in np.nonzero(near_edge)[0]])
    lost = n - sum(i in left for i in range(n)) - on_disp.sum()
    check(max(kept.values()) == 0 and wall_left > 0.85 and lost < 0.02 * n,
          "tidying takes out smears over the display, haze at a lens and clouds behind people, and leaves the room",
          "left of them %s; wall around the display kept %.0f%%; other room splats lost %d of %d" % (list(kept.values()), 100 * wall_left, lost, n))
    made = tidy["made"] > 0.5
    put = notes["put_there"][0]
    flat = np.abs((tidy["means"][made] - corners[0]) @ into).max()
    check(made.sum() == put["splats"] and made[put["first_splat"]:].all() and not made[:put["first_splat"]].any() and put["not_filmed"]
          and flat < 1e-4 and tidy["support"][made].max() == 0 and tidy["trust"][made].max() == 0,
          "the display's new surface is flat, comes last in the file and is marked as not filmed", "%d splats" % made.sum())
    # something put by mistake between the display and a camera that saw it free; beside the line of sight and at the other cameras all stays
    see = ca[7]
    mid = lambda p, f: see + f * (np.asarray(p) - see)
    spots = np.array([mid(centre, 0.3), mid(centre, 0.7), mid(corners[0] + 0.1 * right + 0.1 * down, 0.5),              # in the way
                      mid(corners[0] - 0.3 * right, 0.5), mid(corners[2] + 0.3 * down, 0.7), see - 0.5 * (centre - see)])  # beside it, behind the lens
    got = evsplat.before_display(spots, see, corners, 0.25)
    k = len(spots)
    more = dict(means=spots, scales=np.full((k, 3), math.log(0.03)), quats=np.tile([1.0, 0, 0, 0], (k, 1)), opacities=np.full(k, 1.0), sh0=np.zeros((k, 3)),
                shN=np.zeros((k, 0, 3)), support=np.full(k, 3), nviews=np.arange(k) - 100, clear=np.ones(k))
    lamp = dict(room, **{key: np.concatenate([room[key], np.asarray(v).astype(room[key].dtype)]) for key, v in more.items()})
    freed, fnotes = evsplat.tidy_room(lamp, [corners], free_view="^%s$" % re.escape(cams[7]["name"]), log=lambda *_: None)
    plain, _ = evsplat.tidy_room(lamp, [corners], log=lambda *_: None)
    there = lambda m: sorted(x + 100 for x in m["nviews"].tolist() if x < 0)
    check(got.tolist() == [True] * 3 + [False] * 3 and there(plain) == list(range(6)) and there(freed) == [3, 4, 5]
          and fnotes["removed"]["between the display and a camera that saw it free"]["pictures"] == 1,
          "what stands between the display and a camera that saw it free is taken out, what stands beside it stays (--free-view)",
          "%d splats of the room itself lay in the way" % (fnotes["removed"]["between the display and a camera that saw it free"]["splats"] - 3))
    tr = evsplat.splat_trust(dict(support=np.array([0, 1, 2, 3, 9, 9]), clear=np.array([1, 1, 1, 1, 1, 0.1], np.float32)))
    check(np.allclose(tr, [0, 0.35, 0.7, 1, 1, 0.25]), "trust grows with the camera positions and shrinks behind people")
    ply = os.path.join(tmp, "tidy.ply")
    evsplat.export_model(tidy, ply=ply, support_property="support", log=lambda *_: None)
    back = evsplat.read_ply(ply)
    check(np.allclose(back["trust"], tidy["trust"]) and np.array_equal(back["made"], tidy["made"])
          and os.path.getsize(os.path.join(tmp, "tidy.trust.u8")) == len(tidy["means"]), "trust and made are in the PLY, and trust beside it")

    # pictures, drawn on the processor
    try:
        import numba  # noqa: F401
    except ImportError as e:
        print("SKIP  pictures drawn on the processor: %s" % e)
        return
    a, alpha, _ = evsplat.CpuRenderer(room).render(K0, cams[5]["R"], cams[5]["t"], W, H)
    K, Rm, tm, w_, h_ = c
    b, _, _ = evsplat.CpuRenderer(moved).render(K, Rm, tm, w_, h_)
    d = np.abs(a.astype(int) - b.astype(int))
    check(alpha.mean() > 0.9 and d.mean() < 0.5 and a.std() > 10, "the moved room looks the same through the moved camera (processor)",
          "mean difference %.2f grey levels" % d.mean())
    look = dict(pos=[4.6, 2.0, 1.6], look_at=centre.tolist(), fov=60.0, size=[W, H])
    K, Rm, tm, w_, h_ = evsplat.camera_from(tidy, look)
    img, _, sup = evsplat.CpuRenderer(tidy).render(K, Rm, tm, w_, h_)
    u, v, _ = project(K, Rm, tm, corners)
    box = img[int(v.min()) + 4:int(v.max()) - 4, int(u.min()) + 4:int(u.max()) - 4].astype(int)
    check(box.size > 1000 and box.max() < 25, "seen from the room the display is one clean dark surface", "brightest value in it %d" % box.max())
    # a splat beside the camera and just in front of the lens plane must not fog the picture
    fog = evsplat.pick_splats(room, slice(None))
    p = np.asarray(ca[5]) + cams[5]["R"][0] * 1.5 + cams[5]["R"][2] * 0.15
    for key, v in {"means": p[None], "scales": np.full((1, 3), math.log(0.05)), "quats": [[1, 0, 0, 0]], "opacities": [4.0], "sh0": [[3.0] * 3],
                   "shN": np.zeros((1, 0, 3)), "support": [1], "nviews": [0], "clear": [1]}.items():
        fog[key] = np.concatenate([fog[key], np.asarray(v).astype(fog[key].dtype)])
    f, _, _ = evsplat.CpuRenderer(fog).render(K0, cams[5]["R"], cams[5]["t"], W, H)
    check(np.array_equal(f, a), "a splat beside the camera, out of view, leaves no haze in the picture")
    # the same for a long thin one that runs past the camera; but one that reaches into the view is drawn
    R5, seen = cams[5]["R"], []
    for right, ahead, size in ((1.5, 0.15, (0.02, 1.4, 0.1)), (1.5, 1.0, (1.4, 0.02, 0.02))):
        long_ = evsplat.pick_splats(room, slice(None))
        one = {"means": (np.asarray(ca[5]) + R5[0] * right + R5[2] * ahead)[None], "scales": np.log([size]), "quats": evsplat.rot_to_quat(R5.T)[None],
               "opacities": [4.0], "sh0": [[3.0] * 3], "shN": np.zeros((1, 0, 3)), "support": [1], "nviews": [0], "clear": [1]}
        for key, v in one.items():
            long_[key] = np.concatenate([long_[key], np.asarray(v).astype(long_[key].dtype)])
        f, _, _ = evsplat.CpuRenderer(long_).render(K0, R5, cams[5]["t"], W, H)
        seen.append(float(np.abs(f.astype(int) - a.astype(int)).mean()))
    check(seen[0] == 0 and seen[1] > 0.05, "a long thin splat beside the camera leaves no haze either, one that reaches into the view is drawn",
          "mean change of the picture %.3f and %.3f grey levels" % tuple(seen))


# ---- the GPU part -----------------------------------------------------------

def test_gradients(torch):
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(3)
    n = 150
    sp = {"means": (torch.rand(n, 3, generator=gen) - 0.5) * torch.tensor([3.0, 2.0, 1.0]) + torch.tensor([0, 0, 4.0]),
          "scales": torch.log(torch.rand(n, 3, generator=gen) * 0.25 + 0.08),
          "quats": torch.randn(n, 4, generator=gen), "opacities": torch.randn(n, generator=gen),
          "sh0": torch.randn(n, 1, 3, generator=gen), "shN": torch.zeros(n, 0, 3)}
    sp = {k: v.to(dev).requires_grad_(True) for k, v in sp.items()}
    K = torch.tensor(K0, dtype=torch.float32, device=dev)
    vm = torch.eye(4, device=dev)
    wts = torch.rand(H, W, 3, generator=gen).to(dev).double()

    def loss(packed):
        col, alpha, _ = evsplat._raster(torch, sp, vm, K, W, H, 0, 0.01, packed=packed)
        return (col[0].double() * wts).mean() + 0.3 * alpha.double().mean()

    grads = {}
    for packed in (True, False):
        for v in sp.values():
            v.grad = None
        loss(packed).backward()
        grads[packed] = {k: v.grad.clone() for k, v in sp.items() if v.grad is not None}
    worst = max(float((grads[True][k] - grads[False][k]).abs().max() / grads[False][k].abs().max().clamp_min(1e-12))
                for k in ("means", "scales", "quats", "opacities", "sh0"))
    check(worst < 1e-3, "gradients agree between the packed and the plain layout", "largest difference %.1e" % worst)

    # The renderer cuts every splat off where it gets faint (about three sigma). Moving or resizing a
    # splat moves that edge; finite differences see it, the analytic gradient does not. For a lone
    # splat that is 5% of the size gradient, so the two agree to a few percent, not exactly. A
    # miscompiled kernel (wrong sign, missing term) would be off by far more.
    worst, every = {}, []
    with torch.no_grad():
        for key, eps in (("means", 1e-2), ("scales", 2e-2), ("opacities", 5e-2)):
            g = grads[False][key]
            flat = g.abs().flatten()
            rel = []
            for idx in torch.topk(flat, 6).indices.tolist():
                p = sp[key].view(-1)
                old = float(p[idx])
                f = {}
                for k in (-2, -1, 1, 2):
                    p[idx] = old + k * eps
                    f[k] = float(loss(False))
                p[idx] = old
                fd = (-f[2] + 8 * f[1] - 8 * f[-1] + f[-2]) / (12 * eps)
                rel.append(abs(fd - float(g.flatten()[idx])) / max(abs(fd), 1e-12))
            worst[key] = max(rel)
            every += rel
    # The camera's own gradient, which --refine-poses learns from, on what it is used for: the difference
    # between a picture and the same room drawn from a camera that is a little off. (Random weights per pixel,
    # as above, do not work here: over a shift of the whole room their sum nearly cancels, and what is left is
    # the cut-off of the splats.)
    poses = evsplat.PoseChange(torch, 1, dev)
    still = {k: v.detach() for k, v in sp.items()}
    off = torch.tensor([0.02, -0.03, 0.025, 0.06, 0.05, -0.08], device=dev)
    with torch.no_grad():
        poses.d[0] = off
        seen_there = evsplat._raster(torch, still, poses.matrix(0) @ vm, K, W, H, 0, 0.01)[0][0].double()
        carried = evsplat._raster(torch, poses.carry(0, still, vm), vm, K, W, H, 0, 0.01)[0][0].double()
        poses.d[0] = 0.0

    def apart():
        col = evsplat._raster(torch, poses.carry(0, still, vm), vm, K, W, H, 0, 0.01, packed=True)[0]
        return ((col[0].double() - seen_there) ** 2).mean()

    apart().backward()
    g, rel = poses.d.grad[0].clone(), []
    with torch.no_grad():
        for k in range(6):
            f = {}
            for e in (-2, -1, 1, 2):
                poses.d[0, k] = e * 4e-3
                f[e] = float(apart())
            poses.d[0, k] = 0.0
            fd = (-f[2] + 8 * f[1] - 8 * f[-1] + f[-2]) / (12 * 4e-3)
            part = g[:3] if k < 3 else g[3:]
            rel.append(abs(fd - float(g[k])) / float(part.abs().max()))
    same = float((seen_there - carried).abs().max())
    check(max(rel) < 0.10 and same < 2e-2 and float((g * off).sum()) < 0, "the gradient for a camera's place and direction matches finite differences",
          "largest error %.3f of the largest part (turns %.3f, shifts %.3f); moving the room or the camera gives the same picture to %.4f"
          % (max(rel), max(rel[:3]), max(rel[3:]), same))

    check(max(every) < 0.10 and float(np.median(every)) < 0.03,
          "gradients match finite differences to within the renderer's cut-off",
          "largest relative error: positions %.3f, sizes %.3f, opacities %.3f; median %.3f over %d numbers"
          % (worst["means"], worst["scales"], worst["opacities"], float(np.median(every)), len(every)))


def test_gpu(tmp):
    import torch
    from PIL import Image, ImageDraw
    from scipy import ndimage
    dev = torch.device("cuda")
    rng = np.random.default_rng(7)
    t_start = time.time()

    test_gradients(torch)

    gt, gt_cols = make_room(rng)
    cams = make_cameras(rng)
    ren = evsplat.Renderer(gt)
    images, masks = os.path.join(tmp, "images"), os.path.join(tmp, "masks")
    clean, person, display = {}, {}, {}
    corners =np.array([[DISPLAY_X[0], BACK_Y, DISPLAY_Z[0]], [DISPLAY_X[1], BACK_Y, DISPLAY_Z[0]],
                        [DISPLAY_X[1], BACK_Y, DISPLAY_Z[1]], [DISPLAY_X[0], BACK_Y, DISPLAY_Z[1]]])
    for k, c in enumerate(cams):
        rgb, alpha, _ = ren.render(K0, c["R"], c["t"], W, H)
        if k == 0:
            check(alpha.mean() > 0.9 and rgb.std() > 10, "own renderer draws the known room",
                  "%.0f%% of the first picture covered" % (100 * alpha.mean()))
            try:
                cpu, ca, _ = evsplat.CpuRenderer(gt).render(K0, c["R"], c["t"], W, H)
                d = np.abs(cpu.astype(int) - rgb.astype(int))
                check(d.mean() < 1.0 and (d > 8).mean() < 0.01, "the processor draws the same picture as the GPU",
                      "mean difference %.2f grey levels, over 8 in %.2f%% of values" % (d.mean(), 100 * (d > 8).mean()))
            except SystemExit:
                print("SKIP  the processor's picture against the GPU's: numba is missing")
        gain = np.array(GAINS[c["group"]]) * (1 + rng.uniform(-0.03, 0.03))
        img = np.clip(rgb.astype(np.float64) / 255.0 * gain, 0, 1)
        clean[c["name"]] = img.copy()
        pil = Image.fromarray((img * 255).round().astype(np.uint8))
        mask = Image.new("L", (W, H), 255)
        u, v, z = project(K0, c["R"], c["t"], corners)
        if (z > 0.1).all():                                  # the display shows a bright green "slide"
            poly = [(float(a), float(b)) for a, b in zip(u, v)]
            ImageDraw.Draw(pil).polygon(poly, fill=(20, 250, 30))
            ImageDraw.Draw(mask).polygon(poly, fill=0)
        display[c["name"]] = np.asarray(mask) == 0
        if c["train"] and k % 2 == 0:                        # a "person" in magenta in half the pictures
            cx, cy = rng.uniform(60, W - 60), rng.uniform(120, 170)
            box = [cx - 22, cy - 55, cx + 22, cy + 55]
            ImageDraw.Draw(pil).ellipse(box, fill=(255, 0, 255))
            ImageDraw.Draw(mask).ellipse(box, fill=0)
            pm = Image.new("L", (W, H), 0)
            ImageDraw.Draw(pm).ellipse(box, fill=255)
            person[c["name"]] = np.asarray(pm) > 0
        img8, m8 = np.asarray(pil), ndimage.minimum_filter(np.asarray(mask), size=7)
        if c["group"] == "c":                                # this group was filmed through a lens with distortion
            img8 = np.clip(np.rint(distort(img8, K1_DIST, 1)), 0, 255).astype(np.uint8)
            m8 = distort(m8, K1_DIST, 0).astype(np.uint8)
        for folder, arr, name in ((images, img8, c["name"]), (masks, m8, c["name"] + ".png")):
            os.makedirs(os.path.dirname(os.path.join(folder, name)), exist_ok=True)
            Image.fromarray(arr).save(os.path.join(folder, name))
        if c["group"] == "b":                                # and this one has 16-bit files: one training, both depths
            import cv2
            cv2.imwrite(os.path.splitext(os.path.join(images, c["name"]))[0] + ".tif", img8[:, :, ::-1].astype(np.uint16) * 257)
    pick = rng.choice(len(gt["means"]), 1500, replace=False)
    sparse = gt["means"][pick] + rng.normal(0, 0.02, (len(pick), 3))
    write_colmap_text(os.path.join(tmp, "sparse"), cams, sparse, np.rint(gt_cols[pick] * 255).astype(int))

    quiet = lambda *_: None
    scene = evsplat.load_scene(os.path.join(tmp, "sparse"), images, masks, log=quiet)
    views = scene["views"]
    by_name = {c["name"]: c for c in cams}
    check(len(views) == len(cams) and all(v["has_mask"] for v in views)
          and all((v["kind"] == "opencv") == (v["group"] == "c") for v in views)
          and all((v["image"].dtype == np.uint16) == (v["group"] == "b") for v in views),
          "scene loaded: %d pictures, every one with its mask, %d with 16 bits" % (len(views), sum(v["image"].dtype == np.uint16 for v in views)))
    tviews = [v for v in views if by_name[v["name"]]["train"]]
    labels = [by_name[v["name"]]["position"] for v in tviews]

    # support of the known splats against plain geometry
    raw = {"means": gt["means"], "scales": gt["scales"], "quats": gt["quats"], "opacities": gt["opacities"],
           "sh0": gt["sh0"].reshape(-1, 1, 3), "shN": gt["shN"]}
    raw = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in raw.items()}
    gv = evsplat._gpu_views(torch, tviews, dev, np.zeros(3), 1.0)
    sup, nv, clear = evsplat.compute_support(torch, raw, gv)
    sup, nv = sup.cpu().numpy().astype(int), nv.cpu().numpy()
    lower, upper = geometric_support(gt["means"].astype(np.float64), 0.065, tviews, labels)
    clear = lower == upper
    within = ((sup >= lower) & (sup <= upper)).mean()
    exact = (sup[clear] == lower[clear]).mean()
    P = gt["means"]
    surface = np.select([np.all(P >= PILLAR[0] - 1e-3, axis=1) & np.all(P <= PILLAR[1] + 1e-3, axis=1),
                         P[:, 2] == 0, P[:, 1] == BACK_Y, P[:, 0] == 0], ["pillar", "floor", "back wall", "left wall"],
                        "right wall")
    outside = (sup < lower) | (sup > upper)
    out_by = ", ".join("%s %d" % (s, outside[surface == s].sum()) for s in ("floor", "back wall", "left wall", "right wall", "pillar"))
    check(within > 0.99 and exact > 0.98 and clear.mean() > 0.25,
          "support of the known splats matches plain geometry",
          "inside the geometric bounds for %.2f%% of %d splats (%d below, %d above; outside: %s); exactly right for %.2f%% of the %.0f%% that are clear cases"
          % (100 * within, len(sup), (sup < lower).sum(), (sup > upper).sum(), out_by, 100 * exact, 100 * clear.mean()))
    check(sup.max() == len(TRAIN_POS) and nv.max() > len(TRAIN_POS) and (sup == 0).sum() > 100,
          "pictures from the same tripod count once",
          "most positions for one splat %d of %d, most pictures %d, never seen %d splats"
          % (sup.max(), len(TRAIN_POS), nv.max(), (sup == 0).sum()))
    under = (gt["means"][:, 0] > 2.7) & (gt["means"][:, 0] < 3.3) & (gt["means"][:, 1] > 3.1) & \
            (gt["means"][:, 1] < 3.3) & (gt["means"][:, 2] < 0.01)
    shown = (gt["means"][:, 1] == BACK_Y) & (gt["means"][:, 0] > DISPLAY_X[0] + 0.15) & \
            (gt["means"][:, 0] < DISPLAY_X[1] - 0.15) & (gt["means"][:, 2] > DISPLAY_Z[0] + 0.15) & \
            (gt["means"][:, 2] < DISPLAY_Z[1] - 0.15)
    check(under.sum() > 0 and sup[under].max() == 0 and shown.sum() > 20 and sup[shown].max() == 0,
          "hidden floor under the pillar and the always-masked display count as never seen")
    sup2, _, _ = evsplat.compute_support(torch, raw, gv + gv)
    check(np.array_equal(sup2.cpu().numpy(), sup), "showing every picture twice does not change the support")

    # train with the two extra positions held out
    cfg = evsplat.config(steps=3000, max_splats=25000, holdout="match:/h", log_every=0)
    t0 = time.time()
    model, report = evsplat.train_room(scene, cfg, log=quiet)
    rows = report.pop("holdout")
    print("      trained %d steps in %.0f s (%.0f steps a second), %d splats, %.2f GB"
          % (report["steps"], time.time() - t0, report["steps_per_second"], report["splats"], report["gpu_memory_gb"]))
    psnr, psnr_fit = np.mean([r["psnr"] for r in rows]), np.mean([r["psnr_fit"] for r in rows])
    ssim = np.mean([r["ssim"] for r in rows])
    far = min(r["nearest_training_camera"]["distance_world"] for r in rows)
    check(len(rows) == 4 and psnr > 24 and ssim > 0.80 and far > 0.3,
          "held-out views from new positions are close to the truth",
          "PSNR %.1f dB (%.1f after colour fit), SSIM %.3f, nearest training camera %.2f m away"
          % (psnr, psnr_fit, ssim, far))
    summary = evsplat.write_holdout(os.path.join(tmp, "out"), rows, log=quiet)
    check(os.path.isfile(os.path.join(tmp, "out", "holdout_sheet.jpg")) and summary["pictures"] == 4
          and len(os.listdir(os.path.join(tmp, "out", "holdout"))) == 4, "holdout numbers and pictures written")

    # colour corrections: the ratio between groups is what was applied
    g = model["meta"]["appearance"]["groups"]
    # Measured on the room's own colours: the room is mostly greyish, so a little of one channel
    # mixed into another looks the same as plain gain, and only the effect on real colours is fixed.
    diag = {k: np.diag(np.array(g[k]["A"])) for k in "abc"}
    base = np.array(BASE)
    seen_as = {k: base @ np.array(g[k]["A"]).T + np.array(g[k]["b"]) for k in "abc"}
    err = {k: np.abs(seen_as[k] / seen_as["a"] - np.array(GAINS[k])).max() for k in "bc"}
    err_diag = {k: np.abs(diag[k] / diag["a"] - np.array(GAINS[k])).max() for k in "bc"}
    mean_A = np.mean([np.array(v["A"]) for v in model["meta"]["appearance"]["images"].values()], axis=0)
    # Training on a GPU does not repeat exactly, even with one seed: seven runs gave 0.004 to 0.024 (b) and
    # 0.015 to 0.052 (c). Without any correction it would be 0.38 and 0.22.
    check(err["b"] < 0.08 and err["c"] < 0.08 and max(err_diag.values()) < 0.12 and np.abs(mean_A - np.eye(3)).max() < 1e-3,
          "per-group colour corrections recovered, average held at no change",
          "largest error in gain ratio on the room's colours %.3f (b), %.3f (c); on the plain gains alone %.3f, %.3f"
          % (err["b"], err["c"], err_diag["b"], err_diag["c"]))

    # nothing masked leaks into the room
    tr = evsplat.Renderer(model)
    cam_by = {c["name"]: c for c in model["meta"]["cameras"]}
    leak, fidelity = [], []
    for name, pm in person.items():
        c = cam_by[name]
        rgb, _, _ = tr.render(np.array(c["K"]).reshape(3, 3), np.array(c["R"]).reshape(3, 3), np.array(c["t"]),
                              c["w"], c["h"], look=tr.find_look(name))
        inner = ndimage.binary_erosion(pm, iterations=3) & ~ndimage.binary_dilation(display[name], iterations=6)
        inner[:12], inner[-12:], inner[:, :12], inner[:, -12:] = False, False, False, False
        if inner.sum() < 200:              # the display is tested on its own below
            continue
        a = rgb.astype(np.float64)[inner] / 255
        b = clean[name][inner]
        leak.append(float(np.mean(np.minimum(a[:, 0], a[:, 2]) - a[:, 1])))
        fidelity.append(-10 * math.log10(max(np.mean((a - b) ** 2), 1e-9)))
    check(max(leak) < 0.12 and np.mean(fidelity) > 17,
          "the masked person did not train the room: the room behind shows instead",
          "magenta excess at most %.3f, room behind the person %.1f dB" % (max(leak), np.mean(fidelity)))
    m = model["means"]
    in_display = (np.abs(m[:, 1] - BACK_Y) < 0.25) & (m[:, 0] > DISPLAY_X[0] + 0.2) & (m[:, 0] < DISPLAY_X[1] - 0.2) & \
                 (m[:, 2] > DISPLAY_Z[0] + 0.2) & (m[:, 2] < DISPLAY_Z[1] - 0.2)
    in_wall = (np.abs(m[:, 1] - BACK_Y) < 0.25) & (m[:, 0] > 0.6) & (m[:, 0] < 1.6) & (m[:, 2] > 1.3) & (m[:, 2] < 1.9)
    green = (0.5 + evsplat.C0 * model["sh0"])
    greenish = ((green[:, 1] > 0.6) & (green[:, 0] < 0.35) & (green[:, 2] < 0.35)).mean()
    check(in_display.sum() < 0.2 * in_wall.sum() and greenish < 0.005,
          "the masked display did not train the room: it is left empty",
          "%d splats in the display area against %d in the same area of open wall; %.2f%% green splats"
          % (in_display.sum(), in_wall.sum(), 100 * greenish))

    # support of the trained room
    # Seen from the held-out cameras, each pixel's support must agree with that of the known room.
    ts = model["support"].astype(int)
    truth = evsplat.Renderer(dict(gt, support=sup.astype(np.uint8)))
    diffs = []
    for c in [x for x in model["meta"]["cameras"] if x["role"] == "holdout"]:
        cam = (np.array(c["K"]).reshape(3, 3), np.array(c["R"]).reshape(3, 3), np.array(c["t"]), c["w"], c["h"])
        _, a1, s1 = truth.render(*cam)
        _, a2, s2 = tr.render(*cam)
        both = (a1 > 0.5) & (a2 > 0.5) & (s1 > 0.5)
        diffs.append(np.abs(s1 - s2)[both])
    diffs = np.concatenate(diffs)
    solid = 1 / (1 + np.exp(-model["opacities"])) > 0.3
    behind = solid & (np.abs(m[:, 1] - BACK_Y) < 0.1) & (m[:, 0] > 2.7) & (m[:, 0] < 3.3) & (m[:, 2] > 0.3) & (m[:, 2] < 1.7)
    open_wall = solid & (np.abs(m[:, 1] - BACK_Y) < 0.1) & (m[:, 0] > 0.8) & (m[:, 0] < 2.0) & (m[:, 2] > 0.5) & (m[:, 2] < 2.2)
    region = lambda q, x0, x1, z0, z1: (np.abs(q[:, 1] - BACK_Y) < 0.1) & (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 2] > z0) & (q[:, 2] < z1)
    known_behind, known_open = np.median(sup[region(P, 2.7, 3.3, 0.3, 1.7)]), np.median(sup[region(P, 0.8, 2.0, 0.5, 2.2)])
    # The per-splat medians are printed but not judged: a trained wall is several faint layers, and
    # the ones at the back, which hardly show, count fewer positions than the one known layer. Nor is their
    # number behind the pillar judged: 2 to 21 in seven runs.
    middle = lambda q: "%g" % np.median(q) if len(q) else "none there"
    check(ts.min() >= 1 and diffs.mean() < 0.7 and (diffs <= 1).mean() > 0.85 and open_wall.sum() > 20,
          "support of the trained room agrees with the known room, pixel by pixel, from new viewpoints",
          "mean difference %.2f positions, within one for %.1f%% of pixels; per-splat median behind the pillar %s (%d splats; known room %g), on open wall %s (%d; known %g)"
          % (diffs.mean(), 100 * (diffs <= 1).mean(), middle(ts[behind]), behind.sum(), known_behind, middle(ts[open_wall]), open_wall.sum(), known_open))

    # training in turns: stopped twice, carried on from the checkpoint, as good as in one go
    small = [v for v in views if by_name[v["name"]]["group"] in ("a", "b")]
    part = dict(scene, views=small)
    short = dict(steps=700, max_splats=12000, holdout="match:/h", log_every=0)
    _, r1 = evsplat.train_room(part, evsplat.config(**short), log=quiet)
    ck = os.path.join(tmp, "checkpoint.pt")
    turns, r2 = 0, {"unfinished": True}
    while r2["unfinished"] and turns < 60:
        m2, r2 = evsplat.train_room(part, evsplat.config(turn_minutes=max(0.01, r1["train_seconds"] / 60 / 3), checkpoint=ck, **short), log=quiet)
        turns += 1
    p1, p2 = [np.mean([q["psnr"] for q in r["holdout"]]) for r in (r1, r2)]
    check(not r2["unfinished"] and turns >= 2 and r2["steps"] == 700 and abs(p1 - p2) < 1.5,
          "training in turns goes on from its checkpoint and ends as good as in one go",
          "%d turns, held-out PSNR %.1f dB against %.1f dB in one go" % (turns, p2, p1))

    # pictures given no weight do not train the room: here every second one is plain magenta
    spoilt = [dict(v, image=np.full_like(v["image"], (255, 0, 255)), name=v["name"] + ".bad") if k % 2 and "/t" in v["name"] else v for k, v in enumerate(small)]
    n_bad, tint = sum(v["name"].endswith(".bad") for v in spoilt), {}
    for label, weights in (("they count", ()), ("weight 0", ((".bad$", 0.0),))):
        m_, _ = evsplat.train_room(dict(part, views=spoilt), evsplat.config(**dict(short, appearance=False, weights=weights)), log=quiet)
        c_ = np.clip(0.5 + evsplat.C0 * m_["sh0"].reshape(-1, 3), 0, 1)
        size_ = np.sort(np.exp(m_["scales"].astype(float)), axis=1)[:, 1:].prod(axis=1) / (1 + np.exp(-m_["opacities"].reshape(-1)))
        tint[label] = float(np.average((c_[:, 0] + c_[:, 2]) / 2 - c_[:, 1], weights=size_))
    check(n_bad >= 3 and tint["they count"] > 0.15 and abs(tint["weight 0"]) < 0.05, "pictures given weight 0 do not train the room (%d of %d, plain magenta)" % (n_bad, len(spoilt)),
          "magenta in the room %.3f with weight 0, %.3f when they count" % (tint["weight 0"], tint["they count"]))

    # a room filmed from one place only: distances cannot be told from the pictures; estimates put things in place
    one = [dict(v) for v in views if by_name[v["name"]]["position"] == 1]
    inv = {}
    for v in one + [v for v in views if not by_name[v["name"]]["train"] and by_name[v["name"]]["group"] == "b"]:
        R_, t_ = v["R"], v["t"]
        zc = (gt["means"] @ R_.T + t_)[:, 2]
        img, al = evsplat.cpu_raster(gt["means"], gt["quats"], np.exp(gt["scales"]), np.full(len(zc), 0.97), (1 / np.maximum(zc, 0.05))[:, None],
                                     R_, t_, v["K"], v["w"], v["h"])
        inv[v["name"]] = img[..., 0] / np.maximum(al, 0.05)
        v["true_depth_ok"] = al > 0.9
    far_view = [v for v in views if v["name"] in inv and not by_name[v["name"]]["train"]]

    def depth_error(m):
        """How wrong the distances are that the trained room shows to a camera from another place."""
        e = []
        for v in far_view:
            zc = (m["means"].astype(np.float64) @ v["R"].T + v["t"])[:, 2]
            img, al = evsplat.cpu_raster(m["means"], m["quats"], np.exp(m["scales"]), 1 / (1 + np.exp(-m["opacities"])), (1 / np.maximum(zc, 0.05))[:, None],
                                         v["R"], v["t"], v["K"], v["w"], v["h"])
            ok = (al > 0.5) & v["true_depth_ok"]
            e.append((np.abs(img[..., 0] / np.maximum(al, 0.05) / inv[v["name"]] - 1))[ok])
        return float(np.median(np.concatenate(e)))

    few = dict(scene, views=one, xyz=np.zeros((0, 3)), rgb=np.zeros((0, 3), np.uint8))
    m5, _ = evsplat.train_room(dict(few, xyz=scene["xyz"][::20], rgb=scene["rgb"][::20]), evsplat.config(steps=1000, max_splats=12000, log_every=0), log=quiet)
    m8, _ = evsplat.train_room(dict(few, xyz=scene["xyz"][::20], rgb=scene["rgb"][::20]),
                               evsplat.config(steps=1000, max_splats=12000, log_every=0, spread_weight=0.25), log=quiet)
    for v in one:
        v["invz"] = inv[v["name"]] * (1 + 0.03 * np.sin(np.arange(v["w"]) / 40.0))[None]       # right to 3%
    m6, _ = evsplat.train_room(dict(few, xyz=scene["xyz"][::20], rgb=scene["rgb"][::20]), evsplat.config(steps=1000, max_splats=12000, log_every=0), log=quiet)
    d5, d6 = depth_error(m5), depth_error(m6)
    check(d6 < 0.05 and d6 < 0.6 * d5, "filmed from one place, estimated distances put the room where it is (--depths)",
          "distance error seen from another place %.1f%% with estimates, %.1f%% without" % (100 * d6, 100 * d5))

    def strung_out(m):
        """How far what one pixel shows is spread along the line of sight, as a share of the distance (median, trained pictures)."""
        e = []
        for v in one:
            iz = 1 / np.maximum((m["means"].astype(np.float64) @ v["R"].T + v["t"])[:, 2], 0.05)
            img, al = evsplat.cpu_raster(m["means"], m["quats"], np.exp(m["scales"]), 1 / (1 + np.exp(-m["opacities"])), np.stack([iz, iz * iz], axis=1),
                                         v["R"], v["t"], v["K"], v["w"], v["h"])
            d1, d2 = img[..., 0] / np.maximum(al, 0.05), img[..., 1] / np.maximum(al, 0.05)
            e.append((np.sqrt(np.maximum(d2 - d1 * d1, 0)) / np.maximum(d1, 1e-6))[al > 0.5])
        return float(np.median(np.concatenate(e)))

    m7, _ = evsplat.train_room(dict(few, xyz=scene["xyz"][::20], rgb=scene["rgb"][::20]),
                               evsplat.config(steps=1000, max_splats=12000, log_every=0, spread_weight=0.25), log=quiet)
    s5, s6, s7, s8, d7 = strung_out(m5), strung_out(m6), strung_out(m7), strung_out(m8), depth_error(m7)
    # with good distance estimates the splats are tight anyway, so the effect is looked for where they are missing
    check(s8 < 0.6 * s5 and s7 < 0.02 and d7 < 0.05, "what one pixel shows is pressed together at one distance (--spread-weight)",
          "strung out over %.1f%% of the distance, %.1f%% without; where distances are estimated %.1f%% and %.1f%%, distance error there %.1f%%"
          % (100 * s8, 100 * s5, 100 * s7, 100 * s6, 100 * d7))

    # Cameras that are a little wrong are put right by the training. Measured in pixels, as the distance between where
    # the known room's points should appear and where they do: in a picture a small turn and a small step aside look almost
    # the same, so the angle alone says little. What all cameras have in common (the whole room turned with them) cannot be
    # seen in any picture and is taken out first.
    from scipy.spatial.transform import Rotation
    wrong, right = [], [v for v in views if by_name[v["name"]]["train"]]
    for v in right:
        R2 = Rotation.from_rotvec(rng.normal(0, math.radians(0.25), 3)).as_matrix() @ v["R"]
        wrong.append(dict(v, R=R2, t=-R2 @ v["center"]))

    def off_by(cams_):
        """Median pixel error per picture; cams_ are (R, t) in the order of `right`."""
        R_, t_ = np.stack([c[0] for c in cams_]), np.stack([c[1] for c in cams_])
        C_ = -np.einsum("nij,ni->nj", R_, t_)
        Rs, s_, ts = evsplat.fit_similarity(C_, R_, np.stack([v["center"] for v in right]), np.stack([v["R"] for v in right]))
        out_ = []
        for v, R1, C1 in zip(right, R_, C_):
            R1, C1 = R1 @ Rs.T, s_ * Rs @ C1 + ts
            a_, b_ = gt["means"] @ v["R"].T + v["t"], (gt["means"] - C1) @ R1.T
            uv = lambda p: p[:, :2] / p[:, 2:] * F + [W / 2, H / 2]
            ok_ = (a_[:, 2] > 0.5) & (b_[:, 2] > 0.5) & (uv(a_) > 0).all(axis=1) & (uv(a_) < [W, H]).all(axis=1)
            out_.append(np.median(np.linalg.norm(uv(a_)[ok_] - uv(b_)[ok_], axis=1)))
        return np.array(out_)

    bent = dict(scene, views=wrong)
    m3, r3 = evsplat.train_room(bent, evsplat.config(steps=2000, max_splats=15000, refine_poses=True, log_every=0), log=quiet)
    _, r4 = evsplat.train_room(bent, evsplat.config(steps=2000, max_splats=15000, log_every=0), log=quiet)
    after = {c["name"]: (np.array(c["R"]).reshape(3, 3), np.array(c["t"])) for c in m3["meta"]["cameras"]}
    e0, e1 = off_by([(v["R"], v["t"]) for v in wrong]), off_by([after[v["name"]] for v in right])
    check(np.median(e1) < 0.65 * np.median(e0) and r3["final_l1"] < r4["final_l1"], "cameras wrong by a pixel or two are corrected by the training (--refine-poses)",
          "points off by %.2f pixels before, %.2f after (median picture); picture error %.4f, without the correction %.4f"
          % (np.median(e0), np.median(e1), r3["final_l1"], r4["final_l1"]))

    # save, export, command line
    out = os.path.join(tmp, "out")
    evsplat.save_model(os.path.join(out, "model.npz"), model)
    evsplat.export_model(model, ply=os.path.join(out, "room.ply"), log=quiet)
    c = [x for x in model["meta"]["cameras"] if x["role"] == "holdout"][0]
    Kc, Rc, tc = np.array(c["K"]).reshape(3, 3), np.array(c["R"]).reshape(3, 3), np.array(c["t"])
    a, _, _ = tr.render(Kc, Rc, tc, c["w"], c["h"])
    b, _, _ = evsplat.Renderer(evsplat.read_ply(os.path.join(out, "room.ply"))).render(Kc, Rc, tc, c["w"], c["h"])
    check(np.abs(a.astype(int) - b.astype(int)).max() <= 1, "the exported PLY renders the same picture as the model")
    pos = -Rc.T @ tc
    png, sup_png = os.path.join(out, "cli.png"), os.path.join(out, "cli_support.png")
    cmd = [sys.executable, TOOL, "render", out, "-o", png, "--pos"] + ["%.6f" % x for x in pos] + \
          ["--dir"] + ["%.6f" % x for x in Rc[2]] + ["--fov", str(FOV), "--size", str(W), str(H), "--support-out", sup_png]
    r = subprocess.run(cmd, capture_output=True, text=True)
    ok = r.returncode == 0 and os.path.isfile(png)
    if ok:
        cli = np.asarray(Image.open(png).convert("RGB")).astype(int)
        sup_img = np.asarray(Image.open(sup_png))
        ok = cli.shape == (H, W, 3) and np.abs(cli - a.astype(int)).mean() < 2.0 and sup_img.max() >= 17 * 3
    check(ok, "command line: render from a position, a direction and a lens gives the same view, with its support map",
          (r.stderr or r.stdout).strip()[-200:] if r.returncode else "")
    r = subprocess.run([sys.executable, TOOL, "export", out, "--ply", os.path.join(out, "x.ply"), "--splat",
                        os.path.join(out, "x.splat"), "--support-property", "support", "--min-support", "2"],
                       capture_output=True, text=True)
    n2 = int((model["support"] >= 2).sum())
    check(r.returncode == 0 and os.path.getsize(os.path.join(out, "x.splat")) == 32 * n2
          and os.path.getsize(os.path.join(out, "x.support.u8")) == n2
          and len(evsplat.read_ply(os.path.join(out, "x.ply"))["means"]) == n2,
          "command line: export with a support floor writes PLY, compact file and side files",
          (r.stderr or r.stdout).strip()[-200:] if r.returncode else "%d of %d splats have two or more" % (n2, len(ts)))
    print("      GPU part took %.0f s" % (time.time() - t_start))


def main():
    keep = sys.argv[sys.argv.index("--keep") + 1] if "--keep" in sys.argv else None
    tmp = keep or tempfile.mkdtemp(prefix="evsplat_test_")
    os.makedirs(tmp, exist_ok=True)
    try:
        test_plain(tmp)
        test_move_and_tidy(tmp)
        test_sixteen_bits(tmp)
        test_depths(tmp)
        why = evsplat.gpu_problem()
        if why:
            print("SKIP  rendering, training and support checks: " + why)
        else:
            test_gpu(tmp)
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)
    if FAILS:
        print("%d check(s) FAILED" % len(FAILS))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
