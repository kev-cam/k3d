#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evsplat.py: the static room as Gaussian splats, trained from solved cameras.

The room is what stays the same in every picture. People and the display are
masked out and never train it. Each picture gets its own brightness and colour
correction, so that pictures taken months apart still describe one room. With
the splats comes a count, for each splat, of how many distinct camera positions
saw it, so a viewer can fade what is poorly supported instead of showing a
guess as fact.

    evsplat.py setup
    evsplat.py depths  MODEL IMAGES -o DEPTHS [--width 960]
    evsplat.py train   MODEL IMAGES -o OUT [--masks DIR] [--steps N] [--max-splats N]
    evsplat.py holdout MODEL IMAGES -o OUT [--holdout every:8] [same options as train]
    evsplat.py render  OUT -o view.png --pos X Y Z --look-at X Y Z --fov 60 --size 1280 720
    evsplat.py render  OUT -o view.png --like IMAGE_NAME
    evsplat.py render  OUT -o DIR --cameras cameras.json
    evsplat.py export  OUT --ply room.ply [--splat room.splat] [--support-property support]
    evsplat.py move    OUT transform.json -o OUT2
    evsplat.py tidy    OUT -o ROOM [--display corners.json] [--min-opacity 0.02] [--min-trust 0.1] [--fade]

MODEL is a COLMAP model folder (cameras, images, points3D as .bin or .txt).
IMAGES is the folder the image names in the model refer to. The pictures may
be smaller than the solve used; the lens data is scaled to fit. Lens distortion
is removed when the pictures are loaded. When a 16-bit TIFF of the same picture
lies beside it (`b.tif` for `b.jpg` or `b.view.jpg`, as evstills.py develop
writes them), training uses that one: the solve can work on the brightened
8-bit view and the room still gets the full depth of the raw file.

Masks (--masks DIR): for picture `a/b.jpg` the mask is `a/b.jpg.png`, `a/b.jpg`
or `a/b.png` in DIR. White means "this is room, train on it", black means
"ignore" (--mask-keep black turns that round). A picture without a mask file
is used whole.

Colour correction: picture = A x room colour + b, with A (3x3) and b fitted per
picture. Pictures are put in groups (one recording, one event) by the first
folder of their name, or by --group-regex; a group shares one correction and
each picture adds a small change of its own. The average correction over all
pictures (or over those matching --reference) is held at "no change", which
fixes what the room's own colours are.

Support: after training, every training picture is rendered once more to find
which splats it really shows (in view, not hidden, not masked). Two pictures
count as the same camera position for a splat when, seen from the splat, they
are less than --angle degrees apart (default 3). The count stops at 15. Splats
no picture saw are removed unless --keep-unseen is given.

train writes into OUT:
    model.npz            splats in world units, cameras, corrections, support
    room.ply             standard splat PLY (float properties only)
    room.support.u8      one byte per splat, same order: camera positions that saw it
    room.coverage.json   totals and a coarse grid of support over the room
    train.json           settings, timing, numbers
holdout also writes holdout.json and pictures under OUT/holdout/.

render takes a camera position, a direction (--dir or --look-at), an up vector
(default: the room's, from the solved cameras) and a lens: --fov (degrees,
horizontal), or --focal-mm with --sensor-mm (default 36), or --focal-px.
--support-out writes the support of what is visible in each pixel
(grey value = 17 x count, so 255 is 15 or more). --look NAME applies the
correction of a training picture or group, to match that event's lighting.
--cpu draws on the processor (numba): under a second a picture for some
hundred thousand splats, so a look at the result needs no GPU.

depths (optional) estimates from each single picture how far away things are,
with a small learned model that runs on the processor in a second or two a
picture, and fits the estimate to the solved points. train --depths puts the
first splats there and keeps them near it at first. It helps most where the
room was filmed from one place only, where the pictures alone cannot tell the
distance. Such distances are estimates: the support count still says 1.

train on a shared GPU: --turn-minutes 9 ends the turn after nine minutes with
OUT/checkpoint.pt written and exit code 75; the same command goes on from there.
OUT/preview/ holds the room as it is at the end of each turn.

move carries a room into another space (another solve, metres) with a scale, a
rotation and a shift. tidy makes a room fit for showing: a clean flat surface
in place of the display (which never trains the room), marked as not filmed;
faint splats and those the pictures hardly back are left out; and each splat
gets a "trust" from 0 to 1 (support, and how much of the time it was hidden
behind masked people) that a viewer can fade by.

Needs: numpy; for export nothing more. Training and rendering need a CUDA GPU,
PyTorch and gsplat (Apache-2.0); loading pictures needs Pillow, and OpenCV when
the lens model has distortion. `evsplat.py setup` checks all that and builds
gsplat's CUDA part. On GPUs older than sm_70 (Pascal) it first applies a small
source patch to the installed gsplat, and it picks a gcc the CUDA compiler
accepts.
"""

import argparse
import json
import math
import os
import re
import struct
import sys
import time

import numpy as np

C0 = 0.28209479177387814  # first spherical-harmonic constant
MAX_COUNT = 15            # support counts stop here
TURN_OVER = 75            # exit code of train when its turn on the GPU is over and more is to be done


def die(msg):
    print("evsplat: " + msg, file=sys.stderr)
    sys.exit(2)


# --------------------------------------------------------------------------
# COLMAP models
# --------------------------------------------------------------------------

_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}


def _read_cameras_bin(p):
    cams = {}
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
            name, npar = _MODELS[mid]
            params = struct.unpack("<%dd" % npar, f.read(8 * npar))
            cams[cid] = {"id": cid, "model": name, "width": int(w), "height": int(h), "params": list(params)}
    return cams


def _read_images_bin(p):
    imgs = []
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            (iid,) = struct.unpack("<i", f.read(4))
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            (cid,) = struct.unpack("<i", f.read(4))
            name = bytearray()
            while True:
                c = f.read(1)
                if c in (b"\x00", b""):
                    break
                name += c
            (np2,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * np2, 1)
            imgs.append({"id": iid, "q": q, "t": t, "camera": cid, "name": name.decode("utf-8")})
    return imgs


def _read_points_bin(p):
    xyz, rgb = [], []
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            rec = struct.unpack("<Q3d3BdQ", f.read(51))
            xyz.append(rec[1:4])
            rgb.append(rec[4:7])
            f.seek(8 * rec[8], 1)
    return np.array(xyz, dtype=np.float64).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3)


def _data_lines(p):
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                yield line.rstrip("\n")


def _read_cameras_txt(p):
    cams = {}
    for line in _data_lines(p):
        s = line.split()
        if len(s) < 5:
            continue
        cid = int(s[0])
        cams[cid] = {"id": cid, "model": s[1], "width": int(s[2]), "height": int(s[3]),
                     "params": [float(x) for x in s[4:]]}
    return cams


def _read_images_txt(p):
    imgs = []
    want_points = False
    for line in _data_lines(p):
        if want_points:            # the line of 2D points, which may be empty
            want_points = False
            continue
        s = line.split()
        if len(s) < 10:
            continue
        imgs.append({"id": int(s[0]), "q": tuple(float(x) for x in s[1:5]),
                     "t": tuple(float(x) for x in s[5:8]), "camera": int(s[8]),
                     "name": " ".join(s[9:])})
        want_points = True
    return imgs


def _read_points_txt(p):
    xyz, rgb = [], []
    for line in _data_lines(p):
        s = line.split()
        if len(s) < 7:
            continue
        xyz.append([float(x) for x in s[1:4]])
        rgb.append([int(x) for x in s[4:7]])
    return np.array(xyz, dtype=np.float64).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3)


def read_colmap(path):
    """Cameras (dict by id), images (list) and points (xyz, rgb) of a COLMAP model folder."""
    j = lambda n: os.path.join(path, n)
    if os.path.isfile(j("cameras.bin")) and os.path.isfile(j("images.bin")):
        cams, imgs = _read_cameras_bin(j("cameras.bin")), _read_images_bin(j("images.bin"))
        pts = _read_points_bin(j("points3D.bin")) if os.path.isfile(j("points3D.bin")) else None
    elif os.path.isfile(j("cameras.txt")) and os.path.isfile(j("images.txt")):
        cams, imgs = _read_cameras_txt(j("cameras.txt")), _read_images_txt(j("images.txt"))
        pts = _read_points_txt(j("points3D.txt")) if os.path.isfile(j("points3D.txt")) else None
    else:
        die("no COLMAP model in %s (need cameras and images as .bin or .txt)" % path)
    if pts is None:
        pts = (np.zeros((0, 3)), np.zeros((0, 3), np.uint8))
    imgs.sort(key=lambda im: im["name"])
    return cams, imgs, pts


def read_tracks(path):
    """For every picture of a COLMAP model the solved points it shows: {name: (m, 3) positions}."""
    j = lambda n: os.path.join(path, n)
    pos, out = {}, {}
    if os.path.isfile(j("images.bin")) and os.path.isfile(j("points3D.bin")):
        with open(j("points3D.bin"), "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                rec = struct.unpack("<Q3d3BdQ", f.read(51))
                pos[rec[0]] = rec[1:4]
                f.seek(8 * rec[8], 1)
        with open(j("images.bin"), "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                f.seek(64, 1)
                name = bytearray()
                while True:
                    c = f.read(1)
                    if c in (b"\x00", b""):
                        break
                    name += c
                (k,) = struct.unpack("<Q", f.read(8))
                ids = np.frombuffer(f.read(24 * k), dtype=[("x", "<f8"), ("y", "<f8"), ("p", "<i8")])["p"]
                out[name.decode("utf-8")] = ids
    else:
        for line in _data_lines(j("points3D.txt")):
            q = line.split()
            if len(q) >= 7:
                pos[int(q[0])] = tuple(float(x) for x in q[1:4])
        lines = list(_data_lines(j("images.txt")))
        for a, b in zip(lines[0::2], lines[1::2]):
            out[" ".join(a.split()[9:])] = np.array([int(x) for x in b.split()[2::3]], dtype=np.int64)
    return {n: np.array([pos[p] for p in sorted(set(int(i) for i in ids if int(i) in pos))]).reshape(-1, 3) for n, ids in out.items()}


def quat_to_rot(q):
    """Rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def camera_intrinsics(cam):
    """K (3x3), distortion in OpenCV order, and the kind: 'pinhole', 'opencv' or 'fisheye'."""
    m, p = cam["model"], cam["params"]
    kind, d = "pinhole", []
    if m == "SIMPLE_PINHOLE":
        fx = fy = p[0]; cx, cy = p[1], p[2]
    elif m == "PINHOLE":
        fx, fy, cx, cy = p[:4]
    elif m == "SIMPLE_RADIAL":
        fx = fy = p[0]; cx, cy = p[1], p[2]; d = [p[3], 0.0, 0.0, 0.0]
    elif m == "RADIAL":
        fx = fy = p[0]; cx, cy = p[1], p[2]; d = [p[3], p[4], 0.0, 0.0]
    elif m == "OPENCV":
        fx, fy, cx, cy = p[:4]; d = list(p[4:8])
    elif m == "FULL_OPENCV":
        fx, fy, cx, cy = p[:4]; d = list(p[4:12])
    elif m == "OPENCV_FISHEYE":
        fx, fy, cx, cy = p[:4]; d = list(p[4:8]); kind = "fisheye"
    else:
        die("camera model %s is not handled; undistort the pictures first "
            "(colmap image_undistorter) and give the undistorted model" % m)
    if kind == "pinhole" and any(abs(x) > 0 for x in d):
        kind = "opencv"
    if kind == "opencv" and not any(abs(x) > 1e-12 for x in d):
        kind, d = "pinhole", []
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return K, d, kind


def look_at_pose(pos, direction, up):
    """World-to-camera R, t for a camera at pos looking along direction (x right, y down, z forward)."""
    f = np.asarray(direction, dtype=np.float64)
    f = f / np.linalg.norm(f)
    u = np.asarray(up, dtype=np.float64)
    r = np.cross(f, u)
    if np.linalg.norm(r) < 1e-8:       # looking straight up or down: any right vector will do
        r = np.cross(f, [1.0, 0.0, 0.0])
        if np.linalg.norm(r) < 1e-8:
            r = np.cross(f, [0.0, 1.0, 0.0])
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return R, -R @ np.asarray(pos, dtype=np.float64)


def lens_to_focal_px(width, fov=None, focal_mm=None, sensor_mm=36.0, focal_px=None):
    """Focal length in pixels from one of: horizontal field of view (degrees), focal length in mm, or pixels."""
    if focal_px:
        return float(focal_px)
    if focal_mm:
        return float(focal_mm) / float(sensor_mm) * width
    if not fov:
        fov = 60.0
    return 0.5 * width / math.tan(math.radians(fov) / 2)


def group_of(name, regex=None):
    """The group (one recording, one event) a picture belongs to."""
    if regex:
        m = re.search(regex, name)
        if m:
            return m.group(1) if m.groups() else m.group(0)
    n = name.replace("\\", "/")
    if "/" in n:
        return n.split("/")[0]
    stem = os.path.splitext(n)[0]
    g = re.sub(r"[-_. ]?\d+$", "", stem)
    return g if g else "all"


def pick_holdout(names, spec):
    """Indices of the pictures to leave out. spec: none | every:K | match:REGEX | list:FILE."""
    if not spec or spec == "none":
        return []
    kind, _, arg = spec.partition(":")
    if kind == "every":
        k = int(arg)
        return [i for i in range(len(names)) if i % k == k // 2]
    if kind == "match":
        return [i for i, n in enumerate(names) if re.search(arg, n)]
    if kind == "list":
        with open(arg, "r", encoding="utf-8") as f:
            want = set(x.strip() for x in f if x.strip())
        return [i for i, n in enumerate(names) if n in want]
    die("holdout must be none, every:K, match:REGEX or list:FILE, not %r" % spec)


# --------------------------------------------------------------------------
# Splat files
# --------------------------------------------------------------------------

def ply_properties(n_rest):
    return (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
            + ["f_rest_%d" % i for i in range(n_rest)]
            + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])


def write_ply(path, model, support_property=None):
    """Standard splat PLY: float properties, binary little endian. Optionally one more float
    property holding the support count, and then also "trust" and "made" when the room has them
    (see tidy)."""
    n = len(model["means"])
    shN = model["shN"].reshape(n, -1, 3)
    rest = shN.transpose(0, 2, 1).reshape(n, -1)      # all red terms, then green, then blue
    props = ply_properties(rest.shape[1])
    cols = [model["means"], np.zeros((n, 3), np.float32), model["sh0"].reshape(n, 3), rest,
            model["opacities"].reshape(n, 1), model["scales"], model["quats"]]
    if support_property:
        props.append(support_property)
        cols.append(model["support"].reshape(n, 1).astype(np.float32))
        for k in ("trust", "made"):
            if model.get(k) is not None:
                props.append(k)
                cols.append(model[k].reshape(n, 1).astype(np.float32))
    data = np.concatenate([np.asarray(c, dtype="<f4").reshape(n, -1) for c in cols], axis=1)
    head = "ply\nformat binary_little_endian 1.0\ncomment made by evsplat.py\nelement vertex %d\n" % n
    head += "".join("property float %s\n" % p for p in props) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        f.write(np.ascontiguousarray(data, dtype="<f4").tobytes())


def read_ply(path):
    """Read a splat PLY (binary little endian) into a model dict."""
    types = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
             "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4"}
    with open(path, "rb") as f:
        fields, n, in_vertex = [], 0, False
        line = f.readline().strip()
        if line != b"ply":
            die("%s is not a PLY file" % path)
        while True:
            line = f.readline()
            if not line:
                die("%s: PLY header has no end" % path)
            s = line.decode("ascii", "replace").split()
            if not s:
                continue
            if s[0] == "format" and s[1] != "binary_little_endian":
                die("%s: only binary little endian PLY is read" % path)
            if s[0] == "element":
                in_vertex = s[1] == "vertex"
                if in_vertex:
                    n = int(s[2])
            elif s[0] == "property" and in_vertex:
                if s[1] == "list":
                    die("%s: list properties are not expected in a splat PLY" % path)
                fields.append((s[2], types[s[1]]))
            elif s[0] == "end_header":
                break
        arr = np.frombuffer(f.read(n * np.dtype(fields).itemsize), dtype=np.dtype(fields), count=n)
    names = arr.dtype.names
    col = lambda *keys: np.stack([arr[k].astype(np.float32) for k in keys], axis=1)
    n_rest = len([k for k in names if k.startswith("f_rest_")])
    rest = col(*["f_rest_%d" % i for i in range(n_rest)]) if n_rest else np.zeros((n, 0), np.float32)
    model = {
        "means": col("x", "y", "z"),
        "sh0": col("f_dc_0", "f_dc_1", "f_dc_2"),
        "shN": rest.reshape(n, 3, -1).transpose(0, 2, 1).copy(),
        "opacities": arr["opacity"].astype(np.float32),
        "scales": col("scale_0", "scale_1", "scale_2"),
        "quats": col("rot_0", "rot_1", "rot_2", "rot_3"),
    }
    sup = [k for k in ("support", "views_support", "n_positions") if k in names]
    model["support"] = (np.clip(np.rint(arr[sup[0]]), 0, 255).astype(np.uint8) if sup
                        else np.full(n, 255, np.uint8))
    model["nviews"] = np.zeros(n, np.int32)
    for k in ("trust", "made"):
        if k in names:
            model[k] = arr[k].astype(np.float32)
    model["meta"] = {"sh_degree": int(round(math.sqrt(n_rest // 3 + 1))) - 1, "scene_scale": 1.0,
                     "support_known": bool(sup), "cameras": [], "appearance": {"groups": {}, "images": {}}}
    return model


def write_splat(path, model):
    """The common compact layout: 32 bytes a splat (position, size, colour and opacity, rotation)."""
    n = len(model["means"])
    rec = np.zeros(n, dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    rec["pos"] = model["means"]
    rec["scale"] = np.exp(model["scales"])
    rgb = np.clip(0.5 + C0 * model["sh0"].reshape(n, 3), 0, 1)
    alpha = 1.0 / (1.0 + np.exp(-model["opacities"].reshape(n, 1)))
    rec["rgba"] = np.rint(np.concatenate([rgb, alpha], axis=1) * 255).astype(np.uint8)
    q = model["quats"] / np.maximum(np.linalg.norm(model["quats"], axis=1, keepdims=True), 1e-12)
    rec["rot"] = np.clip(np.rint(q * 128 + 128), 0, 255).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(rec.tobytes())


def save_model(path, model):
    arrays = {k: model[k] for k in ("means", "scales", "quats", "opacities", "sh0", "shN", "support", "nviews")}
    arrays.update({k: model[k] for k in ("clear", "trust", "made") if model.get(k) is not None})
    np.savez(path, meta=np.array(json.dumps(model["meta"])), **arrays)


def load_model(path):
    """A model from OUT (folder with model.npz), a model.npz, or a splat PLY."""
    if os.path.isdir(path):
        path = os.path.join(path, "model.npz")
    if not os.path.isfile(path):
        die("no model at %s" % path)
    if path.lower().endswith(".ply"):
        return read_ply(path)
    z = np.load(path, allow_pickle=False)
    model = {k: z[k] for k in ("means", "scales", "quats", "opacities", "sh0", "shN", "support", "nviews")}
    model.update({k: z[k] for k in ("clear", "trust", "made") if k in z.files})
    model["meta"] = json.loads(str(z["meta"]))
    return model


SPLAT_ARRAYS = ("means", "scales", "quats", "opacities", "sh0", "shN", "support", "nviews", "clear", "trust", "made")


def pick_splats(model, keep):
    """The same model with only the splats where keep is true (or those of an index array)."""
    return dict(model, **{k: model[k][keep] for k in SPLAT_ARRAYS if model.get(k) is not None})


def fit_similarity(centers_a, rots_a, centers_b, rots_b):
    """Rotation R, scale s and shift t that carry space A into space B, from the same cameras solved
    in both: centre_b = s R centre_a + t. Centres and viewing directions are used together, so
    cameras that all stood in a line, or close together, still fix the rotation. Rotations are
    world-to-camera matrices."""
    A, B = np.asarray(centers_a, dtype=np.float64), np.asarray(centers_b, dtype=np.float64)
    M = sum(np.asarray(rb).T @ np.asarray(ra) for ra, rb in zip(rots_a, rots_b))     # B-from-A rotations, summed
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    a0, b0 = A.mean(axis=0), B.mean(axis=0)
    a1, b1 = (A - a0) @ R.T, B - b0
    den = float((a1 * a1).sum())
    if den < 1e-18:
        die("the cameras stand in one place: the scale between the two solves cannot be told")
    s = float((a1 * b1).sum()) / den
    return R, s, b0 - s * (R @ a0)


def rot_to_quat(R):
    """Quaternion (w, x, y, z) of a rotation matrix."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(np.asarray(R)).as_quat()
    return np.array([w, x, y, z])


def move_model(model, R, s, t):
    """The same room in another space: point_new = s R point + t. Cameras, up and sizes move along."""
    if model["shN"].reshape(len(model["means"]), -1).shape[1]:
        die("only rooms without view-dependent colour (--sh-degree 0) can be moved")
    R, t = np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64)
    w0, x0, y0, z0 = rot_to_quat(R)
    w, x, y, z = np.asarray(model["quats"], dtype=np.float64).T
    q = np.stack([w0 * w - x0 * x - y0 * y - z0 * z, w0 * x + x0 * w + y0 * z - z0 * y,
                  w0 * y - x0 * z + y0 * w + z0 * x, w0 * z + x0 * y - y0 * x + z0 * w], axis=1)
    meta = json.loads(json.dumps(model["meta"]))
    for c in meta.get("cameras", []):
        Rc = np.array(c["R"], dtype=np.float64).reshape(3, 3) @ R.T
        c["t"] = [float(v) for v in s * np.array(c["t"], dtype=np.float64) - Rc @ t]
        c["R"] = [float(v) for v in Rc.reshape(-1)]
    if meta.get("up"):
        meta["up"] = [float(v) for v in R @ np.array(meta["up"])]
    if meta.get("center"):
        meta["center"] = [float(v) for v in s * (R @ np.array(meta["center"])) + t]
    meta["scene_scale"] = float(meta.get("scene_scale", 1.0)) * s
    meta["moved"] = {"scale": float(s), "rotation": R.tolist(), "shift": [float(v) for v in t]}
    return dict(model, means=(s * (model["means"].astype(np.float64) @ R.T) + t).astype(np.float32),
                scales=(model["scales"] + math.log(s)).astype(np.float32), quats=q.astype(np.float32), meta=meta)


# ---- tidying a trained room

def rectangle_axes(corners):
    """Corner, unit vectors right, down and into the wall, width and height of a flat rectangle whose
    corners are given top left, top right, bottom right, bottom left as seen from the room."""
    c = np.asarray(corners, dtype=np.float64).reshape(4, 3)
    right = 0.5 * ((c[1] - c[0]) + (c[2] - c[3]))
    down = 0.5 * ((c[3] - c[0]) + (c[2] - c[1]))
    w, h = np.linalg.norm(right), np.linalg.norm(down)
    if w < 1e-9 or h < 1e-9:
        die("the four corners do not span a rectangle")
    right = right / w
    down = down - right * (down @ right)
    down = down / np.linalg.norm(down)
    return c.mean(axis=0) - 0.5 * w * right - 0.5 * h * down, right, down, np.cross(right, down), float(w), float(h)


def splats_over(model, corners, margin=0.02, front=0.25, back=0.10, reach=0.05):
    """True for the splats that lie on or smear over a rectangle: centre within it (grown by margin), up to
    front before and back behind its plane, or beside it there but reaching more than reach into it."""
    c0, right, down, into, w, h = rectangle_axes(corners)
    p = model["means"].astype(np.float64) - c0
    a, b, d = p @ right, p @ down, p @ into
    out_a = np.maximum(np.maximum(-a, a - w), 0.0)           # how far outside, along each side
    out_b = np.maximum(np.maximum(-b, b - h), 0.0)
    s = np.exp(model["scales"].astype(np.float64))
    w_, x, y, z = (model["quats"] / np.maximum(np.linalg.norm(model["quats"], axis=1, keepdims=True), 1e-12)).astype(np.float64).T
    axes = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w_ * z), 2 * (x * z - w_ * y)], 1),
                     np.stack([2 * (x * y - w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w_ * x)], 1),
                     np.stack([2 * (x * z + w_ * y), 2 * (y * z - w_ * x), 1 - 2 * (x * x + y * y)], 1)], 1)
    size = lambda v: np.sqrt((((axes @ v) * s) ** 2).sum(axis=1))       # one sigma along a direction
    ra, rb, rd = size(right), size(down), size(into)
    slab = (d > -front - rd) & (d < back)
    inside = (out_a <= margin) & (out_b <= margin) & slab
    smear = slab & (1.5 * ra - out_a > reach) & (1.5 * rb - out_b > reach) & ((out_a > 0) | (out_b > 0))
    return inside | smear


def flat_surface(corners, colour=(0.03, 0.03, 0.035), spacing=0.02):
    """Splats for a clean flat rectangle: thin round discs on a grid, all of one colour."""
    c0, right, down, into, w, h = rectangle_axes(corners)
    na, nb = max(2, int(math.ceil(w / spacing))), max(2, int(math.ceil(h / spacing)))
    a, b = np.meshgrid((np.arange(na) + 0.5) * w / na, (np.arange(nb) + 0.5) * h / nb, indexing="ij")
    a, b = a.ravel(), b.ravel()
    n = len(a)
    q = rot_to_quat(np.stack([right, down, into], axis=1))
    return {"means": (c0 + a[:, None] * right + b[:, None] * down).astype(np.float32),
            "scales": np.log(np.tile([0.6 * w / na, 0.6 * h / nb, 0.1 * min(w / na, h / nb)], (n, 1))).astype(np.float32),
            "quats": np.tile(q, (n, 1)).astype(np.float32),
            "opacities": np.full(n, math.log(0.995 / 0.005), np.float32),
            "sh0": np.tile((np.asarray(colour) - 0.5) / C0, (n, 1)).astype(np.float32),
            "shN": np.zeros((n, 0, 3), np.float32), "support": np.zeros(n, np.uint8), "nviews": np.zeros(n, np.int32),
            "clear": np.zeros(n, np.float32), "trust": np.zeros(n, np.float32), "made": np.ones(n, np.float32)}


def splat_trust(model):
    """0 to 1: how far the pictures back a splat. Seen from three positions or more counts in full,
    from two 0.7, from one 0.35; and less when it stood behind masked people in most pictures."""
    sup = model["support"].astype(int)
    base = np.where(sup >= 3, 1.0, np.where(sup == 2, 0.7, np.where(sup == 1, 0.35, 0.0)))
    clear = model.get("clear")
    if clear is not None:
        base = base * np.clip(clear / 0.4, 0.0, 1.0)
    return base.astype(np.float32)


def near_cameras(means, centers, reach):
    """True for splats closer than reach to any of the camera centres."""
    if reach <= 0 or not len(centers):
        return np.zeros(len(means), bool)
    from scipy.spatial import cKDTree
    return cKDTree(centers).query(means, distance_upper_bound=reach)[0] < reach


def before_display(means, center, corners, gap):
    """True for splats between a camera and a rectangle: in the pyramid from the lens to its corners, more than gap before it."""
    c0, right, down, into, w, h = rectangle_axes(corners)
    c, p = np.asarray(center, dtype=np.float64) - c0, means.astype(np.float64) - c0
    far, d = c @ into, p @ into                              # the camera stands at far < 0, the rectangle at 0
    if far > -gap:
        return np.zeros(len(means), bool)
    between = (d > far) & (d < -gap)
    hit = c + (p - c) * (far / np.where(between, far - d, far))[:, None]       # where the line of sight goes through the rectangle's plane
    return between & (hit @ right > 0) & (hit @ right < w) & (hit @ down > 0) & (hit @ down < h)


def tidy_room(model, displays=(), min_opacity=0.0, min_trust=0.0, fade=False, front=0.25, back=0.10,
              colour=(0.03, 0.03, 0.035), clear_cameras=0.0, box=None, free_view=None, log=print):
    """Clean a trained room for showing. Returns (model, notes); the notes say what was taken out and
    what was put there without being filmed."""
    n0 = len(model["means"])
    notes = {"splats_before": n0, "removed": {}, "put_there": []}
    model = dict(model, trust=splat_trust(model), made=np.zeros(n0, np.float32))
    alpha = 1.0 / (1.0 + np.exp(-model["opacities"].reshape(-1).astype(np.float64)))
    area = np.sort(np.exp(model["scales"]), axis=1)[:, 1:].prod(axis=1) * alpha
    centers = np.array([-np.array(c["R"]).reshape(3, 3).T @ np.array(c["t"]) for c in model["meta"].get("cameras", [])
                        if c.get("role") != "holdout"]).reshape(-1, 3)
    lo, hi = (np.asarray(box, dtype=float).reshape(2, 3) if box is not None else (-np.inf, np.inf))
    for label, test in (("outside the box given", lambda: ((model["means"] < lo) | (model["means"] > hi)).any(axis=1)),
                        ("closer than %g to a camera" % clear_cameras, lambda: near_cameras(model["means"], centers, clear_cameras)),
                        ("fainter than %g" % min_opacity, lambda: alpha < min_opacity),
                        ("trusted less than %g" % min_trust, lambda: model["trust"] < min_trust)):
        drop = test()
        if drop.any():
            share = float(area[drop].sum() / max(area.sum(), 1e-12))
            notes["removed"][label] = {"splats": int(drop.sum()), "share_of_surface": round(share, 4)}
            log("%d splats %s removed (%.1f%% of all surface)" % (drop.sum(), label, 100 * share))
            model, alpha, area = pick_splats(model, ~drop), alpha[~drop], area[~drop]
    if fade:
        a2 = np.clip(alpha * np.maximum(model["trust"], 0.05), 1e-4, 1 - 1e-6)
        model = dict(model, opacities=np.log(a2 / (1 - a2)).astype(np.float32))
        notes["faded"] = "every splat's opacity was multiplied by its trust"
    for corners in displays:
        drop = splats_over(model, corners, front=front, back=back)
        model = pick_splats(model, ~drop)
        if free_view:
            names = [c for c in model["meta"].get("cameras", []) if re.search(free_view, c["name"])]
            if not names:
                die("no picture of the room is named like --free-view %s" % free_view)
            spots = np.unique(np.round([-np.array(c["R"]).reshape(3, 3).T @ np.array(c["t"]) for c in names], 3), axis=0)
            inway = np.any([before_display(model["means"], c, corners, front) for c in spots], axis=0)
            model = pick_splats(model, ~inway)
            notes["removed"]["between the display and a camera that saw it free"] = {"splats": int(inway.sum()), "pictures": len(names)}
            log("%d splats between the display and %d cameras that saw it free removed" % (inway.sum(), len(names)))
        new = flat_surface(corners, colour)
        first = len(model["means"])
        k = model["shN"].reshape(first, -1, 3).shape[1]
        new["shN"] = np.zeros((len(new["means"]), k, 3), np.float32)
        joined = {}
        for key in SPLAT_ARRAYS:
            if model.get(key) is not None:
                x, y = np.asarray(model[key]), np.asarray(new[key])
                joined[key] = np.concatenate([x, y.reshape((len(y),) + x.shape[1:]).astype(x.dtype)])
        model = dict(model, **joined)
        notes["put_there"].append({
            "what": "display surface", "not_filmed": True, "first_splat": first, "splats": len(new["means"]),
            "corners": np.asarray(corners, dtype=float).round(4).tolist(), "colour": [float(c) for c in colour],
            "splats_removed_there": int(drop.sum()),
            "explained": "a plain dark rectangle at the measured place of the display. What the display showed was kept "
                         "out of the training; draw the slide on this surface. support 0, trust 0, made 1."})
        log("display: %d smeared splats taken out, a flat surface of %d put there" % (drop.sum(), len(new["means"])))
    if box is not None:
        notes["box"] = [float(x) for x in np.ravel(box)]
    notes["splats_after"] = len(model["means"])
    notes["properties"] = {"support": "distinct camera positions that saw the splat (0 = put there, not filmed)",
                           "trust": "0 to 1, how far the pictures back it; fade by this", "made": "1 = put there, not filmed"}
    return model, notes


def coverage_summary(model, cells=24):
    """Totals and a coarse grid: how well is each part of the room supported."""
    means, sup = model["means"], model["support"].astype(np.int64)
    n = len(means)
    out = {"splats": int(n), "max_count": MAX_COUNT,
           "angle_deg": model["meta"].get("angle_deg"), "min_frac": model["meta"].get("min_frac"),
           "note": "support = number of distinct camera positions that saw the splat (stops at %d)" % MAX_COUNT}
    if n == 0:
        return out
    s = np.exp(model["scales"])
    area = np.sort(s, axis=1)[:, 1:].prod(axis=1) / (1.0 + np.exp(-model["opacities"].reshape(n)))
    tot = float(area.sum()) or 1.0
    out["splats_by_support"] = {str(k): int((sup == k).sum()) for k in range(0, MAX_COUNT + 1) if (sup == k).any()}
    out["surface_share_by_support"] = {
        "0": float(area[sup == 0].sum() / tot), "1": float(area[sup == 1].sum() / tot),
        "2": float(area[sup == 2].sum() / tot), "3_or_more": float(area[sup >= 3].sum() / tot)}
    lo, hi = np.percentile(means, 0.5, axis=0), np.percentile(means, 99.5, axis=0)
    cell = float(max((hi - lo).max(), 1e-9)) / cells
    shape = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
    idx = np.clip(np.floor((means - lo) / cell).astype(int), 0, shape - 1)
    flat = (idx[:, 0] * shape[1] + idx[:, 1]) * shape[2] + idx[:, 2]
    order = np.argsort(flat, kind="stable")
    keys, start = np.unique(flat[order], return_index=True)
    rows = []
    for k, a, b in zip(keys, start, list(start[1:]) + [n]):
        ss = sup[order[a:b]]
        rows.append([int(k // (shape[1] * shape[2])), int(k // shape[2] % shape[1]), int(k % shape[2]),
                     int(b - a), float(np.median(ss)), int(ss.min()), int(ss.max())])
    out["grid"] = {"origin": [float(x) for x in lo], "cell": cell, "shape": [int(x) for x in shape],
                   "columns": ["ix", "iy", "iz", "splats", "median_support", "min_support", "max_support"],
                   "cells": rows}
    return out


def export_model(model, ply=None, splat=None, support_property=None, min_support=0, log=print):
    """Write the PLY (and the compact file), each with its side files. Returns the paths written."""
    if min_support > 0:
        model = pick_splats(model, model["support"] >= min_support)
    written = []
    for path, writer in ((ply, lambda p: write_ply(p, model, support_property)), (splat, lambda p: write_splat(p, model))):
        if not path:
            continue
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        writer(path)
        stem = os.path.splitext(path)[0]
        with open(stem + ".support.u8", "wb") as f:
            f.write(np.minimum(model["support"], 255).astype(np.uint8).tobytes())
        with open(stem + ".coverage.json", "w") as f:
            json.dump(coverage_summary(model), f)
        written += [path, stem + ".support.u8", stem + ".coverage.json"]
        if model.get("trust") is not None:
            with open(stem + ".trust.u8", "wb") as f:
                f.write(np.rint(np.clip(model["trust"], 0, 1) * 255).astype(np.uint8).tobytes())
            written.append(stem + ".trust.u8")
        log("wrote %s (%d splats, %.1f MB)" % (path, len(model["means"]), os.path.getsize(path) / 1e6))
    return written


# --------------------------------------------------------------------------
# GPU side
# --------------------------------------------------------------------------

def _gsplat_root():
    import importlib.util
    spec = importlib.util.find_spec("gsplat")
    return os.path.dirname(spec.origin) if spec and spec.origin else None


def gpu_problem():
    """None when training and rendering can run here; otherwise the reason, in words."""
    try:
        import torch
    except ImportError:
        return "PyTorch is not installed in this Python (%s)" % sys.executable
    if not torch.cuda.is_available():
        return "PyTorch finds no CUDA GPU"
    root = _gsplat_root()
    if root is None:
        return "gsplat is not installed (pip install gsplat, then: evsplat.py setup)"
    if not os.path.isfile(os.path.join(root, "csrc.py")) and not [n for n in os.listdir(root) if n.startswith("csrc.")]:
        # No ready-built CUDA part: gsplat will start its compiler on import. Give it one it can use.
        _pick_host_compiler(log=lambda *_: None, fatal=False)
    try:
        from gsplat.cuda._backend import _C
    except Exception as e:                      # a failed build raises here
        return "gsplat's CUDA part did not build (%s); run: evsplat.py setup" % str(e).splitlines()[0][:200]
    if _C is None:
        return "gsplat's CUDA part is not built (no CUDA toolkit found: set CUDA_HOME); run: evsplat.py setup"
    return None


def need_gpu():
    why = gpu_problem()
    if why:
        die(why)
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    return torch


_OLD_GPU_MARK = "K3D_OLD_GPU_PATCH"
_OLD_GPU_BLOCK = r"""
// K3D_OLD_GPU_PATCH (added by evsplat.py setup): GPUs older than sm_70 have no
// __match_any, so CUDA gives them no cg::labeled_partition. There, every thread
// is a group of its own: the sum over the group is the value itself and each
// thread adds its own gradient with an atomic add. Same result, a little slower.
#if !defined(_CG_HAS_MATCH_COLLECTIVE)
struct SoloGroup {
    inline __device__ unsigned int thread_rank() const { return 0; }
};
inline __device__ void warpSum(float &, SoloGroup &) {}
inline __device__ void warpSum(vec4 &, SoloGroup &) {}
inline __device__ void warpSum(vec3 &, SoloGroup &) {}
inline __device__ void warpSum(vec2 &, SoloGroup &) {}
inline __device__ void warpSum(mat4 &, SoloGroup &) {}
inline __device__ void warpSum(mat3 &, SoloGroup &) {}
inline __device__ void warpSum(mat2 &, SoloGroup &) {}
#define GSPLAT_LABELED_PARTITION(warp, label) SoloGroup()
#else
#define GSPLAT_LABELED_PARTITION(warp, label) cg::labeled_partition(warp, label)
#endif

"""
_OLD_GPU_ANCHOR = "template <class WarpT> inline __device__ void warpMax("


def patch_gsplat_for_old_gpu(log=print):
    """Make the installed gsplat sources compile for GPUs older than sm_70. Safe to run twice.
    The files changed are kept beside the new ones as *.orig."""
    import importlib.util
    import shutil
    spec = importlib.util.find_spec("gsplat")
    if spec is None:
        die("gsplat is not installed")
    root = os.path.dirname(spec.origin)
    utils = os.path.join(root, "cuda", "include", "Utils.cuh")
    csrc = os.path.join(root, "cuda", "csrc")
    if not os.path.isfile(utils):
        log("gsplat here has no CUDA sources (a ready-built package): nothing to patch")
        return 0
    changed = 0
    text = open(utils).read()
    users = [os.path.join(csrc, n) for n in sorted(os.listdir(csrc)) if n.endswith(".cu")]
    users = [p for p in users if "cg::labeled_partition(" in open(p).read()]
    if _OLD_GPU_MARK not in text and (users or "GSPLAT_LABELED_PARTITION" not in text):
        if not users:
            log("this gsplat does not use labeled_partition: nothing to patch")
            return 0
        if _OLD_GPU_ANCHOR not in text:
            die("cannot patch gsplat %s for this GPU: its sources differ from 1.5.3" % root)
        shutil.copy2(utils, utils + ".orig")
        open(utils, "w").write(text.replace(_OLD_GPU_ANCHOR, _OLD_GPU_BLOCK + _OLD_GPU_ANCHOR, 1))
        log("patched " + utils)
        changed += 1
    for p in users:
        shutil.copy2(p, p + ".orig")
        t = open(p).read()
        open(p, "w").write(t.replace("cg::labeled_partition(", "GSPLAT_LABELED_PARTITION("))
        log("patched " + p)
        changed += 1
    if not changed:
        log("gsplat sources are already patched for old GPUs")
    return changed


_SHIM = '''"""Added by evsplat.py setup.

Loads the CUDA part of gsplat that was built once on this machine, so that importing
gsplat never starts a compiler. If gsplat or PyTorch has changed since, it steps aside
(ImportError) and gsplat builds again the usual way.
"""
import importlib.util
import os

import torch

from .version import __version__ as _v

_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_prebuilt")
_want = "gsplat %s torch %s" % (_v, torch.__version__)
try:
    with open(os.path.join(_dir, "built_for.txt")) as _f:
        _have = _f.read().strip()
except OSError:
    _have = None
if _have != _want:
    raise ImportError("gsplat CUDA part was built for [%s], this is [%s]: run evsplat.py setup" % (_have, _want))
_spec = importlib.util.spec_from_file_location("gsplat_cuda", os.path.join(_dir, "gsplat_cuda.so"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
globals().update({_k: _x for _k, _x in vars(_mod).items() if not _k.startswith("__")})
'''


def _keep_built_library(log=print):
    """Copy the CUDA part gsplat has just built into the gsplat package, with a small loader
    (gsplat/csrc.py), so later imports need no compiler, no build cache and no special settings."""
    import shutil
    import gsplat
    import torch
    from torch.utils.cpp_extension import _get_build_directory
    so = os.path.join(_get_build_directory("gsplat_cuda", verbose=False), "gsplat_cuda.so")
    if not os.path.isfile(so):
        log("no built library at %s: gsplat will keep building on import" % so)
        return False
    root = os.path.dirname(gsplat.__file__)
    os.makedirs(os.path.join(root, "_prebuilt"), exist_ok=True)
    shutil.copy2(so, os.path.join(root, "_prebuilt", "gsplat_cuda.so"))
    with open(os.path.join(root, "_prebuilt", "built_for.txt"), "w") as f:
        f.write("gsplat %s torch %s\n" % (gsplat.__version__, torch.__version__))
    with open(os.path.join(root, "csrc.py"), "w") as f:
        f.write(_SHIM)
    log("kept the built library in %s, loaded by %s" % (os.path.join(root, "_prebuilt"), os.path.join(root, "csrc.py")))
    return True


def _pick_host_compiler(log=print, fatal=True):
    """Point CC and CXX at a gcc the CUDA compiler accepts, when the default one is too new."""
    import shutil
    import subprocess
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not home:
        nvcc = shutil.which("nvcc")
        home = os.path.dirname(os.path.dirname(nvcc)) if nvcc else None
    if not home:
        log("no CUDA toolkit found (set CUDA_HOME to its folder)")
        return
    os.environ.setdefault("MAX_JOBS", "8")
    os.environ.setdefault("NVCC_PREPEND_FLAGS", "-Wno-deprecated-gpu-targets")
    os.environ.setdefault("CUDA_HOME", home)
    cfg = os.path.join(home, "include", "crt", "host_config.h")
    limit = None
    if os.path.isfile(cfg):
        m = re.search(r"__GNUC__\s*>\s*(\d+)", open(cfg, errors="replace").read())
        limit = int(m.group(1)) if m else None
    try:
        have = int(subprocess.run([os.environ.get("CC", "gcc"), "-dumpversion"], capture_output=True,
                                  text=True).stdout.strip().split(".")[0])
    except Exception:
        have = None
    log("CUDA toolkit %s accepts gcc up to %s; default gcc is %s" % (home, limit, have))
    if limit and have and have > limit:
        for v in range(limit, limit - 4, -1):
            gcc, gxx = shutil.which("gcc-%d" % v), shutil.which("g++-%d" % v)
            if gcc and gxx:
                os.environ["CC"], os.environ["CXX"] = gcc, gxx
                log("building with %s" % gcc)
                return
        if fatal:
            die("the CUDA compiler needs gcc %d or older and none is installed (install gcc-%d and g++-%d)"
                % (limit, limit, limit))


def cmd_setup(a):
    try:
        import torch
    except ImportError:
        die("PyTorch is not installed in this Python (%s)" % sys.executable)
    print("python   %s" % sys.executable)
    print("torch    %s" % torch.__version__)
    if not torch.cuda.is_available():
        die("PyTorch finds no CUDA GPU. On an old GPU, check that this PyTorch build still supports it.")
    cap = torch.cuda.get_device_capability(0)
    print("gpu      %s (sm_%d%d), PyTorch build covers %s" % (torch.cuda.get_device_name(0), cap[0], cap[1],
                                                              " ".join(torch.cuda.get_arch_list())))
    try:
        import gsplat
    except ImportError:
        die("gsplat is not installed: pip install gsplat (Apache-2.0)")
    print("gsplat   %s" % gsplat.__version__)
    root = os.path.dirname(gsplat.__file__)
    t0 = time.time()
    ready_built = [n for n in os.listdir(root) if n.startswith("csrc.")]
    if a.rebuild and os.path.isfile(os.path.join(root, "csrc.py")):
        os.remove(os.path.join(root, "csrc.py"))
        ready_built = [n for n in ready_built if n != "csrc.py"]
    if ready_built:
        print("the CUDA part is already built (%s)" % ", ".join(ready_built))
    else:
        _pick_host_compiler()
        if cap < (7, 0):
            patch_gsplat_for_old_gpu()
        print("building the CUDA part of gsplat (a few minutes, once) ...")
    why = gpu_problem()
    if why:
        die(why)
    if not ready_built:
        _keep_built_library()
    from gsplat import rasterization
    dev = torch.device("cuda")
    means = torch.tensor([[0.0, 0.0, 3.0]], device=dev)
    col = torch.tensor([[1.0, 0.5, 0.25]], device=dev, requires_grad=True)
    K = torch.tensor([[[60.0, 0, 32], [0, 60.0, 32], [0, 0, 1]]], device=dev)
    img, alpha, _ = rasterization(means, torch.tensor([[1.0, 0, 0, 0]], device=dev), torch.full((1, 3), 0.3, device=dev),
                                  torch.tensor([0.9], device=dev), col, torch.eye(4, device=dev)[None], K, 64, 64)
    img.sum().backward()
    ok = float(alpha.detach()[0, 32, 32, 0]) > 0.5 and float(col.grad.abs().sum()) > 0
    print("render   %s (%.0f s including any build)" % ("ok" if ok else "WRONG", time.time() - t0))
    if not ok:
        die("the test render came out wrong")
    # A fresh Python without the build settings must find the library too.
    import subprocess
    env = {k: v for k, v in os.environ.items() if k not in ("CC", "CXX", "NVCC_PREPEND_FLAGS", "MAX_JOBS")}
    r = subprocess.run([sys.executable, "-c", "from gsplat.cuda._backend import _C; print(_C.__name__)"],
                       capture_output=True, text=True, env=env)
    where = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    if r.returncode != 0 or not where:
        die("a fresh Python could not load gsplat's CUDA part: " + (r.stderr.strip().splitlines() or ["?"])[-1][:300])
    print("ready    (a fresh Python loads it as %s%s)"
          % (where, "" if where == "gsplat.csrc" else "; it is rebuilt or checked by the compiler on each start"))


def _could_show(torch, sp, viewmat, K, w, h):
    """1 for splats that can show in the picture, 0 for those well outside its field of view. A splat
    beside the camera, just in front of the lens plane, would otherwise be drawn as a haze over the
    whole picture: the flat approximation used for drawing breaks down there. Against each edge of the
    view (1.3 times as wide as the picture) a splat counts with its real reach in that direction, three
    sigma: a long thin one that runs past the camera must not slip through because it is long."""
    with torch.no_grad():
        R = viewmat[:3, :3]
        p = sp["means"] @ R.T + viewmat[:3, 3]
        q = sp["quats"] / sp["quats"].norm(dim=1, keepdim=True).clamp_min(1e-12)
        qw, qx, qy, qz = q.unbind(dim=1)
        axes = torch.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy),
                            2 * (qx * qy - qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qw * qx),
                            2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)], dim=1).reshape(-1, 3, 3)
        axes = (axes @ R.T) * torch.exp(sp["scales"])[:, :, None]                 # the three half axes, seen by the camera
        ok = torch.ones(len(p), dtype=torch.bool, device=p.device)
        for k, sign, wide in ((0, -1.0, K[0, 2] / K[0, 0]), (0, 1.0, (w - K[0, 2]) / K[0, 0]),
                              (1, -1.0, K[1, 2] / K[1, 1]), (1, 1.0, (h - K[1, 2]) / K[1, 1])):
            beyond = sign * p[:, k] - 1.3 * wide * p[:, 2]
            reach = (sign * axes[:, :, k] - 1.3 * wide * axes[:, :, 2]).norm(dim=1)
            ok &= beyond <= 3 * reach
        return ok.to(p.dtype)


def _inverse_depth(sp, viewmat, near):
    z = sp["means"] @ viewmat[2, :3] + viewmat[2, 3]
    return 1.0 / z.clamp_min(near)[:, None]


def _raster(torch, sp, viewmat, K, w, h, sh_degree, near, colors=None, packed=True, **kw):
    """One picture. sp holds raw parameters (log sizes, logit opacities). Returns colour, alpha, info."""
    from gsplat import rasterization
    if colors is None:
        colors = torch.cat([sp["sh0"], sp["shN"]], dim=1) if sp["shN"].shape[1] else sp["sh0"]
    else:
        sh_degree = None
    return rasterization(sp["means"], sp["quats"], torch.exp(sp["scales"]),
                         torch.sigmoid(sp["opacities"]) * _could_show(torch, sp, viewmat, K, w, h), colors, viewmat[None], K[None], w, h, sh_degree=sh_degree, near_plane=near,
                         packed=packed, **kw)


def _window(torch, dev):
    g = torch.tensor([math.exp(-(x - 5) ** 2 / (2 * 1.5 ** 2)) for x in range(11)])
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous().to(dev)


def _ssim_map(torch, a, b, win):
    F = torch.nn.functional
    mu_a, mu_b = F.conv2d(a, win, padding=5, groups=3), F.conv2d(b, win, padding=5, groups=3)
    s_aa = F.conv2d(a * a, win, padding=5, groups=3) - mu_a * mu_a
    s_bb = F.conv2d(b * b, win, padding=5, groups=3) - mu_b * mu_b
    s_ab = F.conv2d(a * b, win, padding=5, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (s_aa + s_bb + c2))


def image_scores(torch, pred, gt, keep, win):
    """L1, mean squared error and SSIM between two pictures (H, W, 3, values 0..1), over the
    pixels where keep is true (keep may be None). SSIM only counts windows that lie wholly
    inside kept pixels."""
    F = torch.nn.functional
    a, b = pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
    smap = _ssim_map(torch, a, b, win).mean(dim=1)[0]
    if keep is None:
        return (pred - gt).abs().mean(), ((pred - gt) ** 2).mean(), smap.mean()
    m = keep.to(pred.dtype)
    cnt = m.sum().clamp_min(1.0)
    l1 = ((pred - gt).abs().sum(dim=-1) * m).sum() / (3 * cnt)
    mse = (((pred - gt) ** 2).sum(dim=-1) * m).sum() / (3 * cnt)
    inner = 1.0 - F.max_pool2d(1.0 - m[None, None], 11, 1, 5)[0, 0]
    n_inner = inner.sum()
    # where no window fits between the masks, fall back on L1
    ssim = torch.where(n_inner > 0, (smap * inner).sum() / n_inner.clamp_min(1.0), 1.0 - l1)
    return l1, mse, ssim


def _psnr(mse):
    return float(-10.0 * math.log10(max(float(mse), 1e-12)))


def compute_support(torch, sp, views, angle_deg=3.0, min_frac=0.1, near=0.01, log=None):
    """For every splat: the number of distinct camera positions that saw it (stops at MAX_COUNT)
    and the number of pictures that saw it.

    A picture sees a splat when at least min_frac of the light the splat would send to the
    picture, were nothing in front of it, reaches pixels that are not masked. Two pictures are
    the same camera position for a splat when they are less than angle_deg apart seen from it.
    views: dicts with viewmat, K, w, h, center and keep (bool tensor or None).

    Third result: of all the light the splat sends into the pictures, the share that reaches pixels
    that are not masked. Near 0 means it stood behind people nearly always: what it shows is
    mostly a guess."""
    dev = sp["means"].device
    n = sp["means"].shape[0]
    raw = {k: v.detach() for k, v in sp.items()}
    reps = torch.zeros(n, MAX_COUNT, 3, device=dev)
    count = torch.zeros(n, dtype=torch.long, device=dev)
    nviews = torch.zeros(n, dtype=torch.int32, device=dev)
    lit, clear = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    cos_thr = math.cos(math.radians(angle_deg))
    for i, v in enumerate(views):
        c = torch.ones(n, 1, device=dev, requires_grad=True)
        img, _, meta = _raster(torch, raw, v["viewmat"], v["K"], v["w"], v["h"], None, near, colors=c, packed=False)
        wgt = img[0, ..., 0]
        if v.get("keep") is not None:
            every, = torch.autograd.grad(wgt.sum(), c, retain_graph=True)
            got, = torch.autograd.grad((wgt * v["keep"].to(wgt.dtype)).sum(), c)
            got, every = got[:, 0], every[:, 0]
        else:
            got = every = torch.autograd.grad(wgt.sum(), c)[0][:, 0]
        # every picture counts alike, however large the splat is in it
        full_w = every.clamp_min(1e-9)
        seen_here = every > 0.5
        lit += seen_here
        clear += torch.where(seen_here, got / full_w, torch.zeros_like(got))
        conic = meta["conics"][0]
        det = (conic[:, 0] * conic[:, 2] - conic[:, 1] ** 2).clamp_min(1e-12)
        full = meta["opacities"][0] * (2 * math.pi) / det.sqrt()
        inview = (meta["radii"][0] > 0).all(dim=-1)
        frac = torch.where(inview, got / full.clamp_min(1e-9), torch.zeros_like(got))
        ids = (frac >= min_frac).nonzero()[:, 0]
        if ids.numel() == 0:
            continue
        d = torch.nn.functional.normalize(v["center"][None] - raw["means"][ids], dim=-1)
        cos = (reps[ids] * d[:, None, :]).sum(dim=-1)
        new = (cos.max(dim=1).values < cos_thr) & (count[ids] < MAX_COUNT)
        nid = ids[new]
        reps[nid, count[nid]] = d[new]
        count[nid] += 1
        nviews[ids] += 1
        if log and (i + 1) % 200 == 0:
            log("  support: %d of %d pictures" % (i + 1, len(views)))
    return count.to(torch.uint8), nviews, clear / lit.clamp_min(1.0)


class Appearance:
    """Per-picture colour correction: picture = A x room + b. A group shares one (gA, gb);
    each picture adds a small change (dA, db)."""

    def __init__(self, torch, names, groups, dev):
        self.torch = torch
        self.names = list(names)
        self.group_names = sorted(set(groups))
        gi = {g: i for i, g in enumerate(self.group_names)}
        self.gidx = torch.tensor([gi[g] for g in groups], dtype=torch.long, device=dev)
        self.gA = torch.eye(3, device=dev).repeat(len(self.group_names), 1, 1).requires_grad_(True)
        self.gb = torch.zeros(len(self.group_names), 3, device=dev, requires_grad=True)
        self.dA = torch.zeros(len(self.names), 3, 3, device=dev, requires_grad=True)
        self.db = torch.zeros(len(self.names), 3, device=dev, requires_grad=True)
        # Offsets learn five times slower than gains: a change of exposure or white balance is a
        # gain, and on a room of middling greys the two would otherwise trade against each other.
        self.opt = torch.optim.Adam([{"params": [self.gA], "lr": 2e-3}, {"params": [self.gb], "lr": 4e-4},
                                     {"params": [self.dA], "lr": 1e-3}, {"params": [self.db], "lr": 2e-4}])

    def of(self, i):
        g = self.gidx[i]
        return self.gA[g] + self.dA[i], self.gb[g] + self.db[i]

    def of_group(self, group):
        """The average correction of a group's pictures: what a picture of that group gets
        when it was not trained on."""
        if group in self.group_names:
            sel = self.gidx == self.group_names.index(group)
            A = (self.gA[self.gidx] + self.dA).detach()[sel].mean(dim=0)
            b = (self.gb[self.gidx] + self.db).detach()[sel].mean(dim=0)
            return A, b
        eye = self.torch.eye(3, device=self.gA.device)
        return eye, self.torch.zeros(3, device=self.gA.device)

    def penalty(self, i):
        """Keeps the corrections simple where the pictures do not say otherwise: a picture close
        to its group, and little mixing of colour channels or added offset. In a room of mostly
        grey things, mixing and plain gain look alike; this picks plain gain."""
        A, b = self.of(i)
        mix = A - self.torch.diag(self.torch.diagonal(A))
        return (self.dA[i] ** 2).sum() + (self.db[i] ** 2).sum() + 0.4 * ((mix ** 2).sum() + (b ** 2).sum())

    def hold_average(self, ref):
        """Keep the average correction over the reference pictures at 'no change'."""
        torch = self.torch
        with torch.no_grad():
            A = self.gA[self.gidx] + self.dA
            b = self.gb[self.gidx] + self.db
            self.gA -= A[ref].mean(dim=0) - torch.eye(3, device=A.device)
            self.gb -= b[ref].mean(dim=0)

    def state(self):
        return {"v": [x.detach().cpu() for x in (self.gA, self.gb, self.dA, self.db)], "opt": self.opt.state_dict()}

    def load_state(self, st):
        with self.torch.no_grad():
            for x, y in zip((self.gA, self.gb, self.dA, self.db), st["v"]):
                x.copy_(y.to(x.device))
        self.opt.load_state_dict(st["opt"])

    def to_json(self):
        A = (self.gA[self.gidx] + self.dA).detach().cpu().numpy()
        b = (self.gb[self.gidx] + self.db).detach().cpu().numpy()
        groups = {}
        for g in self.group_names:
            gA, gb = self.of_group(g)
            groups[g] = {"A": gA.cpu().numpy().round(5).tolist(), "b": gb.cpu().numpy().round(5).tolist()}
        return {"groups": groups,
                "images": {n: {"A": A[i].round(5).tolist(), "b": b[i].round(5).tolist()}
                           for i, n in enumerate(self.names)}}


class PoseChange:
    """A small change of position and direction for every training picture, learned with the room
    (--refine-poses): for solves whose cameras are right to a few pixels, not to a fraction of one."""

    def __init__(self, torch, n, dev):
        self.torch = torch
        self.d = torch.zeros(n, 6, device=dev, requires_grad=True)      # turn (radians), shift (training units)
        self.opt = torch.optim.Adam([self.d], lr=3e-5)

    def matrix(self, i):
        """The change as a 4x4 matrix in the camera's own frame: new view matrix = matrix x old one."""
        torch, d = self.torch, self.d[i]
        q = torch.cat([torch.ones(1, device=d.device), 0.5 * d[:3]])
        w, x, y, z = q / q.norm()
        R = torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
                         torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]),
                         torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])])
        return torch.cat([torch.cat([R, d[3:, None]], dim=1), torch.tensor([[0.0, 0, 0, 1]], device=d.device)])

    def carry(self, i, sp, viewmat):
        """Instead of moving the camera, move the room the other way: the picture is the same, and only
        the renderer's gradients for positions and rotations are needed."""
        torch, V, tv = self.torch, viewmat[:3, :3], viewmat[:3, 3]
        M = self.matrix(i)
        R = V.T @ M[:3, :3] @ V
        t = V.T @ (M[:3, :3] @ tv + M[:3, 3] - tv)
        half = V.T @ (0.5 * self.d[i, :3])
        w0, (x0, y0, z0) = torch.ones((), device=V.device), half
        w, x, y, z = sp["quats"].unbind(dim=1)
        q = torch.stack([w0 * w - x0 * x - y0 * y - z0 * z, w0 * x + x0 * w + y0 * z - z0 * y,
                         w0 * y - x0 * z + y0 * w + z0 * x, w0 * z + x0 * y - y0 * x + z0 * w], dim=1)
        return dict(sp.items(), means=sp["means"] @ R.T + t, quats=q)

    def step(self, on=True):
        if on:
            self.opt.step()
        self.opt.zero_grad(set_to_none=True)

    def state(self):
        return {"d": self.d.detach().cpu(), "opt": self.opt.state_dict()}

    def load_state(self, st):
        with self.torch.no_grad():
            self.d.copy_(st["d"].to(self.d.device))
        self.opt.load_state_dict(st["opt"])

    def finish(self, tv, scale, center, log):
        """Put the learned changes into the training views; say how far the cameras moved."""
        torch = self.torch
        cm, deg = [], []
        with torch.no_grad():
            for i, g in enumerate(tv):
                new = (self.matrix(i) @ g["viewmat"]).double()
                old = g["viewmat"].double()
                c0, c1 = -old[:3, :3].T @ old[:3, 3], -new[:3, :3].T @ new[:3, 3]
                cm.append(float((c1 - c0).norm()) * scale)
                deg.append(math.degrees(float(self.d[i, :3].norm())))
                g["viewmat"], g["center"] = new.float(), c1.float()
                R = new[:3, :3].cpu().numpy()
                g["R_new"], g["t_new"] = R, new[:3, 3].cpu().numpy() * scale - R @ center
        out = {"shift_median": round(float(np.median(cm)), 5), "shift_max": round(max(cm), 5),
               "turn_median_deg": round(float(np.median(deg)), 4), "turn_max_deg": round(max(deg), 4)}
        log("cameras moved by the training: median %.4g, most %.4g (units of the solve); turned median %.3f, most %.3f degrees"
            % (out["shift_median"], out["shift_max"], out["turn_median_deg"], out["turn_max_deg"]))
        return out


# --------------------------------------------------------------------------
# Loading a scene
# --------------------------------------------------------------------------

def _find_mask(masks_dir, name):
    stem = os.path.splitext(name)[0]
    for cand in (name + ".png", name, stem + ".png", os.path.basename(name) + ".png",
                 os.path.basename(stem) + ".png"):
        p = os.path.join(masks_dir, cand)
        if os.path.isfile(p):
            return p
    return None


def _deep_file(path):
    """The 16-bit TIFF that belongs to a picture, or None."""
    stem = os.path.splitext(path)[0]
    for s in (stem, stem[:-5] if stem.endswith(".view") else None):
        for e in (".tif", ".tiff"):
            if s and s + e != path and os.path.isfile(s + e):
                return s + e
    return None


def _read_picture(path):
    """A picture as (H, W, 3) RGB, uint8, or uint16 when the file holds 16 bits."""
    from PIL import Image
    if os.path.splitext(path)[1].lower() in (".tif", ".tiff", ".png"):      # PIL cuts 16-bit colour down to 8
        try:
            import cv2
        except ImportError:
            cv2 = None
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED) if cv2 is not None else None
        if im is not None and im.dtype == np.uint16:
            return np.repeat(im[:, :, None], 3, axis=2) if im.ndim == 2 else im[:, :, 2::-1]
    return np.asarray(Image.open(path).convert("RGB"))


def _resized(im, size):
    """`im` at (width, height), filtered the same way for 8 and 16 bits."""
    from PIL import Image
    how = Image.LANCZOS if size[0] < im.shape[1] else Image.BICUBIC
    if im.dtype == np.uint8:
        return np.asarray(Image.fromarray(im).resize(size, how))
    ch = [np.asarray(Image.fromarray(im[..., c].astype(np.float32)).resize(size, how)) for c in range(3)]
    return np.clip(np.rint(np.stack(ch, axis=-1)), 0, 65535).astype(np.uint16)


def _bytes(im):
    """8 bits of a picture, for what cannot use more."""
    return im if im.dtype == np.uint8 else ((im.astype(np.uint32) + 128) // 257).astype(np.uint8)


def _unit(im):
    """A picture tensor as 0..1, whatever its depth."""
    return im.float() / (255.0 if im.element_size() == 1 else 65535.0)


def _load_view(v, images_dir, masks_dir, width, mask_keep, mask_grow):
    from PIL import Image
    p = os.path.join(images_dir, v["name"])
    if not os.path.isfile(p):
        p = os.path.join(images_dir, os.path.basename(v["name"]))
        if not os.path.isfile(p):
            return False
    im, deep = _read_picture(p), _deep_file(p)
    if deep:
        x = _read_picture(deep)
        if abs(x.shape[0] * im.shape[1] / x.shape[1] - im.shape[0]) <= 1:   # the same framing, if not the same size
            im = x
        else:
            v["deep_unused"] = "%s is %dx%d, the picture %dx%d" % (os.path.basename(deep), x.shape[1], x.shape[0], im.shape[1], im.shape[0])
    h0, w0 = im.shape[:2]
    K = v["K_cam"].copy()
    K[0] *= w0 / v["cam_w"]
    K[1] *= h0 / v["cam_h"]
    keep = None
    if masks_dir:
        mp = _find_mask(masks_dir, v["name"])
        if mp:
            m = Image.open(mp).convert("L")
            if m.size != (w0, h0):
                m = m.resize((w0, h0), Image.NEAREST)
            m = np.asarray(m)
            keep = (m > 127) if mask_keep == "white" else (m < 128)
            v["has_mask"] = True
    if v["kind"] != "pinhole":
        try:
            import cv2
        except ImportError:
            die("the lens model has distortion: OpenCV (cv2) is needed to remove it")
        Kc = K.copy()
        Kc[0, 2] -= 0.5
        Kc[1, 2] -= 0.5
        d = np.array(v["dist"], dtype=np.float64)
        if v["kind"] == "fisheye":
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(Kc, d, np.eye(3), Kc, (w0, h0), cv2.CV_32FC1)
        else:
            m1, m2 = cv2.initUndistortRectifyMap(Kc, d, None, Kc, (w0, h0), cv2.CV_32FC1)
        im = cv2.remap(im, m1, m2, cv2.INTER_LINEAR)
        src = np.full((h0, w0), 255, np.uint8) if keep is None else keep.astype(np.uint8) * 255
        keep = cv2.remap(src, m1, m2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127
    if width and width != w0:
        h1 = max(1, int(round(h0 * width / w0)))
        im = _resized(im, (width, h1))
        if keep is not None:
            keep = np.asarray(Image.fromarray(keep.astype(np.uint8) * 255).resize((width, h1), Image.NEAREST)) > 127
        K[0] *= width / w0
        K[1] *= h1 / h0
    if keep is not None and mask_grow > 0:
        from scipy import ndimage
        keep = ndimage.binary_erosion(keep, iterations=int(mask_grow), border_value=1)
    v["image"], v["keep"], v["K"] = np.array(im, order="C"), keep, K
    v["h"], v["w"] = im.shape[:2]
    return True


def load_scene(model_dir, images_dir, masks_dir=None, width=None, mask_keep="white", mask_grow=0,
               group_regex=None, log=print):
    """Read the solved cameras and load the pictures (lens distortion removed) and masks."""
    from concurrent.futures import ThreadPoolExecutor
    cams, imgs, (xyz, rgb) = read_colmap(model_dir)
    views = []
    for im in imgs:
        cam = cams.get(im["camera"])
        if cam is None:
            continue
        K, d, kind = camera_intrinsics(cam)
        R = quat_to_rot(im["q"])
        t = np.array(im["t"], dtype=np.float64)
        views.append({"name": im["name"], "K_cam": K, "dist": d, "kind": kind, "cam_w": cam["width"],
                      "cam_h": cam["height"], "R": R, "t": t, "center": -R.T @ t,
                      "group": group_of(im["name"], group_regex), "has_mask": False})
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        ok = list(ex.map(lambda v: _load_view(v, images_dir, masks_dir, width, mask_keep, mask_grow), views))
    missing = [v["name"] for v, o in zip(views, ok) if not o]
    views = [v for v, o in zip(views, ok) if o]
    if not views:
        die("none of the %d pictures named in %s were found under %s" % (len(imgs), model_dir, images_dir))
    n_masks = sum(1 for v in views if v["has_mask"])
    log("%d pictures loaded in %.0f s (%d named in the model but not found), %d with a mask, %d sparse points"
        % (len(views), time.time() - t0, len(missing), n_masks, len(xyz)))
    n_deep = sum(1 for v in views if v["image"].dtype == np.uint16)
    if n_deep:
        log("%d of the pictures have 16 bits a colour" % n_deep)
    for v in views:
        if "deep_unused" in v:
            log("note: 16-bit file not used: " + v["deep_unused"])
    if masks_dir and n_masks < len(views):
        log("note: %d pictures have no mask file and are used whole" % (len(views) - n_masks))
    return {"views": views, "xyz": xyz, "rgb": rgb, "missing": missing}


def distinct_positions(centers, tol):
    """Greedy grouping of camera centres closer than tol. Returns a label per camera."""
    reps, labels = [], []
    for c in centers:
        for k, r in enumerate(reps):
            if np.linalg.norm(c - r) < tol:
                labels.append(k)
                break
        else:
            reps.append(c)
            labels.append(len(reps) - 1)
    return np.array(labels, dtype=int)


# --------------------------------------------------------------------------
# Depth estimates from single pictures (optional)
# --------------------------------------------------------------------------

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"       # Apache-2.0; the larger ones are non-commercial


def fit_disparity(rel, uv, z):
    """Bring a relative inverse depth map to the solve's scale: 1/z = a rel + b from the solved points
    (pixel positions uv, depths z), robustly, then a smooth local correction. Returns the inverse depth
    map and the median relative error at points left out of the fit, or None when too few points fit."""
    h, w = rel.shape
    ui, vi = np.clip(uv[:, 0].astype(int), 0, w - 1), np.clip(uv[:, 1].astype(int), 0, h - 1)
    d, y = rel[vi, ui].astype(np.float64), 1.0 / z

    def line(d, y):
        wgt = np.ones(len(d))
        a = b = 0.0
        for _ in range(30):
            A = np.stack([d, np.ones_like(d)], axis=1) * wgt[:, None]
            (a, b), *_ = np.linalg.lstsq(A, y * wgt, rcond=None)
            r = np.abs(a * d + b - y) / y
            wgt = 1.0 / np.sqrt(np.maximum(r, 0.02)) / y       # relative errors, few far ones forgiven
        return a, b

    def apply(a, b, uv, d, y, at_u, at_v, at_d):
        base = np.maximum(a * at_d + b, 1e-4)
        ratio = np.clip(y / np.maximum(a * d + b, 1e-4), 0.05, 20.0)
        lr = np.log(ratio)                               # points far off the rest are wrong points, not a bend
        good = np.abs(lr - np.median(lr)) < max(0.10, 3 * 1.48 * np.median(np.abs(lr - np.median(lr))))
        uv, ratio = uv[good], ratio[good]
        s2 = 2 * (0.08 * w) ** 2
        k = np.exp(-((at_u[..., None] - uv[:, 0]) ** 2 + (at_v[..., None] - uv[:, 1]) ** 2) / s2)
        return base * np.exp((k * np.log(ratio)).sum(axis=-1) / (k.sum(axis=-1) + 1.0))

    if len(z) < 12:
        return None
    test = np.arange(len(z)) % 5 == 2
    a, b = line(d[~test], y[~test])
    guess = apply(a, b, uv[~test], d[~test], y[~test], uv[test, 0], uv[test, 1], d[test])
    err = float(np.median(np.abs(guess - y[test]) / y[test]))
    a, b = line(d, y)
    if a <= 0 or err > 0.25:
        return None
    step = 16                                            # the correction is smooth: a coarse grid is enough
    gv, gu = np.mgrid[0:h + step:step, 0:w + step:step].astype(np.float64)
    ones = np.zeros_like(gu)
    corr = apply(0.0, 1.0, uv, np.zeros_like(d), y / np.maximum(a * d + b, 1e-4), gu, gv, ones)
    from scipy import ndimage
    vv, uu = np.mgrid[0:h, 0:w]
    corr = ndimage.map_coordinates(corr, [vv / step, uu / step], order=1, mode="nearest")
    return np.maximum(a * rel + b, 1e-3) * corr, err


def cmd_depths(a):
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as e:
        die("depth estimates need PyTorch and transformers (%s)" % e)
    scene = load_scene(a.model, a.images, None, a.width)
    tracks = read_tracks(a.model)
    torch.set_num_threads(min(a.threads, os.cpu_count() or 1))
    dev = "cuda" if a.gpu and torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(a.weights)
    net = AutoModelForDepthEstimation.from_pretrained(a.weights).eval().to(dev)
    os.makedirs(a.out, exist_ok=True)
    notes, t0 = {}, time.time()
    for v in scene["views"]:
        X = tracks.get(v["name"], np.zeros((0, 3)))
        c = X @ v["R"].T + v["t"]
        ok = c[:, 2] > 1e-6
        u, w_ = v["K"][0, 0] * c[ok, 0] / c[ok, 2] + v["K"][0, 2], v["K"][1, 1] * c[ok, 1] / c[ok, 2] + v["K"][1, 2]
        inside = (u >= 0) & (u < v["w"]) & (w_ >= 0) & (w_ < v["h"])
        path = os.path.join(a.out, v["name"] + ".npy")
        if inside.sum() < 12:
            notes[v["name"]] = {"points": int(inside.sum()), "used": False}
            continue
        with torch.no_grad():
            x = proc(images=_bytes(v["image"]), return_tensors="pt").to(dev)
            rel = net(**x).predicted_depth[None].float()
            rel = torch.nn.functional.interpolate(rel, size=(v["h"], v["w"]), mode="bilinear")[0, 0].cpu().numpy()
        got = fit_disparity(rel, np.stack([u[inside], w_[inside]], axis=1), c[ok, 2][inside])
        notes[v["name"]] = {"points": int(inside.sum()), "used": got is not None,
                            "error_at_points_left_out": round(got[1], 4) if got else None}
        if got:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, got[0].astype(np.float32))
    errs = [n["error_at_points_left_out"] for n in notes.values() if n["used"]]
    with open(os.path.join(a.out, "depths.json"), "w") as f:
        json.dump({"what": "inverse depth per pixel (1 / units of the solve) of the undistorted pictures, estimated from single "
                           "pictures and fitted to the solved points", "model": a.weights, "pictures": notes}, f, indent=1)
    print("depth estimates for %d of %d pictures in %.0f s; median error at solved points left out of the fit %.1f%%"
          % (len(errs), len(notes), time.time() - t0, 100 * np.median(errs) if errs else float("nan")))


def load_depths(scene, folder, log=print):
    from scipy import ndimage
    n = 0
    for v in scene["views"]:
        p = os.path.join(folder, v["name"] + ".npy")
        if os.path.isfile(p):
            z = np.load(p)
            if z.shape != (v["h"], v["w"]):
                z = ndimage.zoom(z, (v["h"] / z.shape[0], v["w"] / z.shape[1]), order=1)
                z = z[:v["h"], :v["w"]] if z.shape[0] >= v["h"] and z.shape[1] >= v["w"] else None
            v["invz"] = z
            n += z is not None
    log("%d of %d pictures have a depth estimate" % (n, len(scene["views"])))


def points_from_depths(views, total, rng):
    """Starting points: unmasked pixels of the pictures, put at their estimated depth."""
    views = [v for v in views if v.get("invz") is not None]
    xyz, rgb = [], []
    for v in views:
        ok = np.isfinite(v["invz"]) & (v["invz"] > 1e-6)         # 0 = no distance known there
        if v["keep"] is not None:
            ok &= v["keep"]
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        idx = rng.choice(idx, size=min(len(idx), max(1, total // len(views))), replace=False)
        y, x = np.unravel_index(idx, ok.shape)
        z = 1.0 / v["invz"][y, x]
        K = v["K"]
        c = np.stack([(x + 0.5 - K[0, 2]) / K[0, 0] * z, (y + 0.5 - K[1, 2]) / K[1, 1] * z, z], axis=1)
        xyz.append((c - v["t"]) @ v["R"])
        rgb.append(_bytes(v["image"][y, x]))
    return (np.concatenate(xyz), np.concatenate(rgb)) if xyz else (np.zeros((0, 3)), np.zeros((0, 3), np.uint8))


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

DEFAULTS = dict(steps=7000, max_minutes=0.0, max_splats=500000, sh_degree=0, strategy="mcmc",
                holdout="none", reference=None, appearance=True, angle=3.0, min_frac=0.1,
                keep_unseen=False, seed=0, ssim_weight=0.2, log_every=500, init_min=5000, near=0.0,
                clear_cameras=0.0, refine_poses=False, turn_minutes=0.0, checkpoint=None, depth_weight=0.2, depth_points=80000,
                weights=(), spread_weight=0.0)


def config(**over):
    cfg = argparse.Namespace(**DEFAULTS)
    for k, v in over.items():
        if k not in DEFAULTS:
            raise KeyError(k)
        setattr(cfg, k, v)
    return cfg


def parse_weights(items):
    """["REGEX=0.3", ...] -> [(regex, 0.3), ...]"""
    out = []
    for item in items or []:
        pattern, _, value = item.rpartition("=")
        try:
            out.append((re.compile(pattern).pattern, float(value)))
        except (ValueError, re.error):
            die("--weight wants REGEX=NUMBER, not %r" % item)
        if not pattern or not 0 <= out[-1][1] <= 100:
            die("--weight wants REGEX=NUMBER with a number from 0 to 100, not %r" % item)
    return out


def picture_weight(name, weights):
    """How much a picture counts in the training: the last pattern found in its name decides, else 1."""
    w = 1.0
    for pattern, value in weights:
        if re.search(pattern, name):
            w = value
    return w


def picture_order(weights, rng):
    """One round through the pictures, shuffled: each comes up as often as its weight says, on average.
    Showing a picture less often is the way to make it count less. Scaling its error down is not: in the
    steps with such a picture the optimiser would follow the other terms alone, which shrink the room."""
    w = np.asarray(weights, dtype=float)
    if (w == 1).all():
        return rng.permutation(len(w))
    while True:
        times = np.floor(w).astype(int) + (rng.random(len(w)) < w - np.floor(w))
        if times.sum():
            return rng.permutation(np.repeat(np.arange(len(w)), times))


def _gpu_views(torch, views, dev, center, scale):
    """Camera matrices in the training frame (world moved by -center and divided by scale)."""
    total = sum(v["image"].nbytes for v in views)
    on_gpu = total < 3e9
    out = []
    for v in views:
        vm = np.eye(4)
        vm[:3, :3] = v["R"]
        vm[:3, 3] = (v["R"] @ center + v["t"]) / scale
        g = {"name": v["name"], "group": v["group"], "w": v["w"], "h": v["h"],
             "viewmat": torch.tensor(vm, dtype=torch.float32, device=dev),
             "K": torch.tensor(v["K"], dtype=torch.float32, device=dev),
             "center": torch.tensor((v["center"] - center) / scale, dtype=torch.float32, device=dev),
             "image": torch.from_numpy(v["image"]), "keep": None}
        if v["keep"] is not None:
            g["keep"] = torch.from_numpy(np.ascontiguousarray(v["keep"])).to(dev)
        if v.get("invz") is not None:
            g["invz"] = torch.from_numpy((v["invz"] * scale).astype(np.float32)).to(dev)
        if on_gpu:
            g["image"] = g["image"].to(dev)
        out.append(g)
    return out


def _init_splats(torch, xyz, rgb, cfg, dev, rng):
    from scipy.spatial import cKDTree
    n = len(xyz)
    if n < cfg.init_min:                         # too few solved points: add grey ones around them
        lo, hi = (xyz.min(0), xyz.max(0)) if n else (-np.ones(3), np.ones(3))
        lo, hi = np.maximum(lo, -4.0), np.minimum(hi, 4.0)
        extra = rng.uniform(lo, hi, size=(cfg.init_min - n, 3))
        xyz = np.concatenate([xyz, extra]) if n else extra
        rgb = np.concatenate([rgb, np.full((len(extra), 3), 128, np.uint8)]) if n else np.full((len(extra), 3), 128, np.uint8)
        n = len(xyz)
    d, _ = cKDTree(xyz).query(xyz, k=min(4, n), workers=8)
    dist = np.sqrt((d[:, 1:] ** 2).mean(axis=1))
    dist = np.clip(dist, 1e-4, 0.05)
    mcmc = cfg.strategy == "mcmc"
    k = (cfg.sh_degree + 1) ** 2
    p = lambda a: torch.nn.Parameter(torch.tensor(a, dtype=torch.float32, device=dev))
    quats = rng.normal(size=(n, 4))
    return torch.nn.ParameterDict({
        "means": p(xyz),
        "scales": p(np.log(dist * (0.1 if mcmc else 1.0))[:, None].repeat(3, axis=1)),
        "quats": p(quats / np.linalg.norm(quats, axis=1, keepdims=True)),
        "opacities": p(np.full(n, math.log(0.5 / 0.5) if mcmc else math.log(0.1 / 0.9))),
        "sh0": p(((rgb.astype(np.float64) / 255.0 - 0.5) / C0)[:, None, :]),
        "shN": p(np.zeros((n, k - 1, 3))),
    })


def train_room(scene, cfg, log=print):
    """Train the room from a loaded scene. Returns (model, report); the model is in world units."""
    torch = need_gpu()
    from gsplat.strategy import DefaultStrategy, MCMCStrategy
    dev = torch.device("cuda")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    views = scene["views"]
    names = [v["name"] for v in views]
    hold = set(pick_holdout(names, cfg.holdout))
    if len(hold) >= len(views):
        die("the holdout rule leaves no pictures to train on")

    # Training frame: centred, with the cameras about one unit across, as the optimiser settings expect.
    centers = np.stack([v["center"] for v in views])
    xyz = scene["xyz"]
    center = np.median(xyz, axis=0) if len(xyz) else centers.mean(axis=0)
    cam_extent = 1.1 * np.linalg.norm(centers - centers.mean(axis=0), axis=1).max()
    pts_extent = 0.35 * np.percentile(np.linalg.norm(xyz - center, axis=1), 90) if len(xyz) else 0.0
    scale = float(max(cam_extent, pts_extent, 1e-9))
    up = -np.stack([v["R"][1] for v in views]).mean(axis=0)
    up = up / max(np.linalg.norm(up), 1e-9)
    near = cfg.near / scale if cfg.near else 0.01

    gv = _gpu_views(torch, views, dev, center, scale)
    tv = [g for i, g in enumerate(gv) if i not in hold]
    hv = [g for i, g in enumerate(gv) if i in hold]
    positions = distinct_positions(centers[[i for i in range(len(views)) if i not in hold]], 0.02 * scale)
    log("training on %d pictures from about %d camera positions, %d held out; scene scale %.4g"
        % (len(tv), positions.max() + 1, len(hv), scale))

    xyz0, rgb0 = xyz, scene["rgb"]
    guided = any(g.get("invz") is not None for g in tv) and cfg.depth_weight > 0
    if guided:
        more, tint = points_from_depths([v for i, v in enumerate(views) if i not in hold], cfg.depth_points, rng)
        xyz0, rgb0 = np.concatenate([xyz0, more]), np.concatenate([rgb0, tint])
        log("depth estimates guide the training: %d starting points from them" % len(more))
    sp = _init_splats(torch, (xyz0 - center) / scale, rgb0, cfg, dev, rng)
    lrs = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": sp[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    gamma = 0.01 ** (1.0 / max(cfg.steps, 1))
    if cfg.strategy == "mcmc":
        # Each refinement adds 5% more splats. Space them so that the limit is reached by 40% of the
        # run and the rest of the steps settle them; at the usual 100 steps apart a short run would
        # still be adding splats near its end, and those stay faint.
        start = min(500, cfg.steps // 10)
        rounds = math.ceil(math.log(max(cfg.max_splats / sp["means"].shape[0], 1.05)) / math.log(1.05))
        every = int(min(100, max(20, (0.4 * cfg.steps - start) / rounds)))
        strategy = MCMCStrategy(cap_max=int(cfg.max_splats), refine_start_iter=start,
                                refine_stop_iter=int(0.85 * cfg.steps), refine_every=every)
        state = strategy.initialize_state()
    else:
        strategy = DefaultStrategy(refine_start_iter=min(500, cfg.steps // 10), refine_stop_iter=int(0.5 * cfg.steps),
                                   reset_every=3000, refine_every=100)
        state = strategy.initialize_state(scene_scale=1.0)
    strategy.check_sanity(sp, opts)
    if cfg.spread_weight > 0 and cfg.sh_degree > 0:
        die("--spread-weight works with --sh-degree 0 only")
    poses = PoseChange(torch, len(tv), dev) if cfg.refine_poses else None

    app = Appearance(torch, [g["name"] for g in tv], [g["group"] for g in tv], dev)
    weight = [picture_weight(g["name"], cfg.weights) for g in tv]
    if not any(weight):
        die("every training picture has weight 0")
    if any(w != 1 for w in weight):
        log("%d of %d pictures count less or more than the others" % (sum(w != 1 for w in weight), len(tv)))
    ref = torch.ones(len(tv), dtype=torch.bool, device=dev)
    if cfg.reference:
        sel = [bool(re.search(cfg.reference, g["name"])) for g in tv]
        if any(sel):
            ref = torch.tensor(sel, dtype=torch.bool, device=dev)
        else:
            log("note: --reference matches no training picture; using the average of all")
    win = _window(torch, dev)

    stop = {"now": False}
    try:
        import signal
        signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    except Exception:
        pass

    order, pos = np.zeros(0, int), 0
    ema, step, stopped = None, 0, ""
    first, spent, turn_over = 0, 0.0, False
    same = {"steps": cfg.steps, "max_splats": cfg.max_splats, "strategy": cfg.strategy, "pictures": [g["name"] for g in tv],
            "sizes": [[g["w"], g["h"]] for g in tv], "refine_poses": bool(cfg.refine_poses), "weights": weight, "spread_weight": cfg.spread_weight}
    if cfg.checkpoint and os.path.isfile(cfg.checkpoint):
        ck = torch.load(cfg.checkpoint, map_location="cpu", weights_only=False)
        if ck["same"] != same:
            die("the checkpoint %s belongs to other settings or pictures; remove it to start again" % cfg.checkpoint)
        for k in lrs:
            sp[k] = torch.nn.Parameter(ck["splats"][k].to(dev))
            opts[k] = torch.optim.Adam([{"params": sp[k], "lr": lrs[k], "name": k}], eps=1e-15)
            opts[k].load_state_dict(ck["opts"][k])
        state.update({k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ck["strategy_state"].items()})
        strategy.refine_every, strategy.refine_start_iter, strategy.refine_stop_iter = ck["strategy_times"]
        app.load_state(ck["appearance"])
        if poses is not None:
            poses.load_state(ck["poses"])
        rng.bit_generator.state = ck["numpy_rng"]
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        order, pos, ema, first, spent = ck["order"], ck["pos"], ck["ema"].to(dev) if ck["ema"] is not None else None, ck["step"], ck["seconds"]
        log("going on from step %d (%.0f s of training so far, %d splats)" % (first, spent, sp["means"].shape[0]))

    def save_checkpoint(at):
        ck = {"same": same, "step": at, "seconds": time.time() - t0, "splats": {k: v.detach().cpu() for k, v in sp.items()},
              "opts": {k: o.state_dict() for k, o in opts.items()}, "strategy_state": state,
              "strategy_times": (strategy.refine_every, strategy.refine_start_iter, strategy.refine_stop_iter),
              "appearance": app.state(), "poses": poses.state() if poses is not None else None,
              "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
              "order": order, "pos": pos, "ema": ema}
        torch.save(ck, cfg.checkpoint + ".part")
        os.replace(cfg.checkpoint + ".part", cfg.checkpoint)

    t_turn = time.time()
    t0 = t_turn - spent                          # time spent in earlier turns counts as well
    step = first
    try:
        for step in range(first, cfg.steps):
            if stop["now"]:
                stopped = "stopped by a signal"
                break
            if cfg.turn_minutes and cfg.checkpoint and time.time() - t_turn > cfg.turn_minutes * 60:
                turn_over = True
                break
            if cfg.max_minutes and time.time() - t0 > cfg.max_minutes * 60:
                stopped = "time limit of %g minutes" % cfg.max_minutes
                break
            if pos >= len(order):
                order, pos = picture_order(weight, rng), 0
            i, pos = int(order[pos]), pos + 1
            v = tv[i]
            deg = min(cfg.sh_degree, step // 1000)
            vm = v["viewmat"]
            sp_ = sp if poses is None else poses.carry(i, sp, vm)
            depth_on = guided and v.get("invz") is not None
            if (depth_on or cfg.spread_weight > 0) and sp["shN"].shape[1] == 0:   # colour and inverse depth in one drawing
                iz = _inverse_depth(sp_, vm, near)
                rgbz = torch.cat([(C0 * sp["sh0"][:, 0] + 0.5).clamp_min(0), iz] + ([iz * iz] if cfg.spread_weight > 0 else []), dim=1)
                col, alpha, info = _raster(torch, sp_, vm, v["K"], v["w"], v["h"], None, near, colors=rgbz, packed=True)
                if cfg.spread_weight > 0:
                    drawn2 = col[0, ..., 4]
                col, drawn = col[..., :3], col[0, ..., 3]
            else:
                col, alpha, info = _raster(torch, sp_, vm, v["K"], v["w"], v["h"], deg, near, packed=True)
                if depth_on:
                    drawn = _raster(torch, sp_, vm, v["K"], v["w"], v["h"], None, near, colors=_inverse_depth(sp_, vm, near))[0][0, ..., 0]
            if cfg.strategy != "mcmc":
                strategy.step_pre_backward(sp, opts, state, step, info)
            pred, alpha = col[0], alpha[0]
            if cfg.appearance:
                A, b = app.of(i)
                pred = pred @ A.T + alpha * b
            pred = pred + (1.0 - alpha) * torch.rand(3, device=dev)
            gt = _unit(v["image"].to(dev))
            l1, _, ssim = image_scores(torch, pred, gt, v["keep"], win)
            loss = (1 - cfg.ssim_weight) * l1 + cfg.ssim_weight * (1 - ssim)
            if cfg.strategy == "mcmc":
                loss = loss + 0.01 * torch.sigmoid(sp["opacities"]).mean() + 0.01 * torch.exp(sp["scales"]).mean()
            if cfg.appearance:
                loss = loss + 0.05 * app.penalty(i)
            if poses is not None:
                loss = loss + 0.5 * (poses.d[i] ** 2).sum()
            if depth_on:                              # strong at first, to put things in place; then the pictures decide
                off = ((drawn / alpha[..., 0].clamp_min(0.05) - v["invz"]).abs() / v["invz"].clamp_min(1e-3)).clamp_max(1.0)
                off = off * (v["invz"] > 0)           # 0 = no distance known there
                if v["keep"] is not None:
                    off = off * v["keep"]
                loss = loss + cfg.depth_weight * 0.05 ** (step / max(cfg.steps, 1)) * off.mean()
            if cfg.spread_weight > 0:                 # what one pixel shows should lie at one distance, not strung out along it
                a_ = alpha[..., 0].clamp_min(0.05)
                mean = drawn / a_
                spread = ((drawn2 / a_ - mean * mean).clamp_min(0) / (mean * mean).detach().clamp_min(1e-6) + 1e-4).sqrt().clamp_max(1.0)
                if v["keep"] is not None:
                    spread = spread * v["keep"]
                loss = loss + cfg.spread_weight * spread.mean()
            loss.backward()
            for o in opts.values():
                o.step()
                o.zero_grad(set_to_none=True)
            if cfg.appearance:
                app.opt.step()
                app.opt.zero_grad(set_to_none=True)
                app.hold_average(ref)
            if poses is not None:
                poses.step(step >= cfg.steps // 10)          # first the room, then the cameras
            lr_now = opts["means"].param_groups[0]["lr"]
            opts["means"].param_groups[0]["lr"] = lr_now * gamma
            if cfg.strategy == "mcmc":
                strategy.step_post_backward(sp, opts, state, step, info, lr=lr_now)
            else:
                if sp["means"].shape[0] >= cfg.max_splats:
                    strategy.refine_stop_iter = min(strategy.refine_stop_iter, step)
                strategy.step_post_backward(sp, opts, state, step, info, packed=True)
            ema = l1.detach() if ema is None else 0.98 * ema + 0.02 * l1.detach()
            if cfg.log_every and (step + 1) % cfg.log_every == 0:
                log("step %6d  L1 %.4f  splats %7d  %.0f s" % (step + 1, float(ema), sp["means"].shape[0], time.time() - t0))
    except KeyboardInterrupt:
        stopped = "interrupted"
    if (turn_over or stopped) and cfg.checkpoint:
        save_checkpoint(step)
    if turn_over:
        log("turn over at step %d of %d; checkpoint written to %s" % (step, cfg.steps, cfg.checkpoint))
        stopped = "turn over, to be continued"
    steps_done = step + 1 if not stopped else step
    train_s = time.time() - t0
    if stopped and not turn_over:
        log("training ended early at step %d: %s" % (steps_done, stopped))
    mem = torch.cuda.max_memory_allocated() / 2 ** 30

    t1 = time.time()
    raw = {k: v.detach() for k, v in sp.items()}
    moved = None
    if poses is not None:
        moved = poses.finish(tv, scale, center, log)
    n_all = raw["means"].shape[0]
    n_near = 0
    if cfg.clear_cameras > 0:                    # nothing of a room hangs just in front of a lens
        tc = torch.stack([g["center"] for g in tv])
        close = torch.zeros(n_all, dtype=torch.bool, device=dev)
        for c in tc:
            close |= ((raw["means"] - c) ** 2).sum(dim=1) < (cfg.clear_cameras / scale) ** 2
        n_near = int(close.sum())
        raw = {k: v[~close] for k, v in raw.items()}
        log("%d splats closer than %g to a camera removed" % (n_near, cfg.clear_cameras))
    support, nviews, clear = compute_support(torch, raw, tv, cfg.angle, cfg.min_frac, near, log)
    if not cfg.keep_unseen:
        keepers = support > 0
        raw = {k: v[keepers] for k, v in raw.items()}
        support, nviews, clear = support[keepers], nviews[keepers], clear[keepers]
    log("support counted in %.0f s: %d splats kept, %d never seen and removed"
        % (time.time() - t1, raw["means"].shape[0], n_all - n_near - raw["means"].shape[0]))

    report = {"steps": steps_done, "stopped": stopped, "unfinished": turn_over, "train_seconds": round(train_s, 1),
              "steps_per_second": round(steps_done / max(train_s, 1e-9), 2), "gpu_memory_gb": round(mem, 2),
              "splats": int(raw["means"].shape[0]), "splats_before_removing_unseen": int(n_all), "removed_near_cameras": n_near, "cameras_moved": moved,
              "pictures_trained": len(tv), "pictures_held_out": len(hv),
              "camera_positions": int(positions.max() + 1), "picture_size": [tv[0]["w"], tv[0]["h"]],
              "final_l1": round(float(ema), 5) if ema is not None else None, "gpu": torch.cuda.get_device_name(0)}
    if hv:
        report["holdout"] = evaluate(torch, raw, support, hv, tv, app if cfg.appearance else None, cfg, near, win, scale)

    q = raw["quats"] / raw["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cams = []
    better = {g["name"]: g for g in tv} if poses is not None else {}
    for i, v in enumerate(views):
        if v["name"] in better:
            v = dict(v, R=better[v["name"]]["R_new"], t=better[v["name"]]["t_new"])
        cams.append({"name": v["name"], "w": v["w"], "h": v["h"], "group": v["group"],
                     "role": "holdout" if i in hold else "train",
                     "K": [round(float(x), 4) for x in v["K"].reshape(-1)],
                     "R": [float(x) for x in v["R"].reshape(-1)], "t": [float(x) for x in v["t"]]})
    model = {
        "means": (raw["means"].cpu().numpy().astype(np.float64) * scale + center).astype(np.float32),
        "scales": (raw["scales"].cpu().numpy() + math.log(scale)).astype(np.float32),
        "quats": q.cpu().numpy().astype(np.float32),
        "opacities": raw["opacities"].cpu().numpy().astype(np.float32),
        "sh0": raw["sh0"].cpu().numpy().reshape(-1, 3).astype(np.float32),
        "shN": raw["shN"].cpu().numpy().astype(np.float32),
        "support": support.cpu().numpy().astype(np.uint8),
        "nviews": nviews.cpu().numpy().astype(np.int32),
        "clear": clear.cpu().numpy().astype(np.float32),
        "meta": {"sh_degree": int(cfg.sh_degree), "scene_scale": scale, "near": near * scale, "center": [float(x) for x in center],
                 "up": [float(x) for x in up], "angle_deg": cfg.angle, "min_frac": cfg.min_frac,
                 "support_known": True, "cameras": cams,
                 "appearance": app.to_json() if cfg.appearance else {"groups": {}, "images": {}}},
    }
    return model, report


def _fit_colour(torch, X, Y):
    """Least squares 4x3 colour fit: Y = X @ S, X = (r, g, b, alpha)."""
    XtX = X.T @ X + 1e-6 * torch.eye(X.shape[1], device=X.device)
    return torch.linalg.solve(XtX, X.T @ Y)


def evaluate(torch, raw, support, hv, tv, app, cfg, near, win, scale):
    """Render the held-out pictures and compare. Two sets of numbers: with the correction of the
    picture's group (nothing of the picture itself is used), and after fitting the 12 colour
    numbers on the picture itself."""
    tc = torch.stack([g["center"] for g in tv])
    tdir = torch.stack([g["viewmat"][2, :3] for g in tv])
    sup = support.float()[:, None]
    rows = []
    with torch.no_grad():
        for v in hv:
            col, alpha, _ = _raster(torch, raw, v["viewmat"], v["K"], v["w"], v["h"], cfg.sh_degree, near)
            col, alpha = col[0], alpha[0]
            gt = _unit(v["image"].to(col.device))
            A, b = app.of_group(v["group"]) if app is not None else (torch.eye(3, device=col.device), 0.0)
            pred = (col @ A.T + alpha * b).clamp(0, 1)
            _, mse, ssim = image_scores(torch, pred, gt, v["keep"], win)
            X = torch.cat([col, alpha], dim=-1)
            sel = v["keep"] if v["keep"] is not None else torch.ones_like(alpha[..., 0], dtype=torch.bool)
            S = _fit_colour(torch, X[sel], gt[sel])
            fit = (X @ S).clamp(0, 1)
            _, mse_f, ssim_f = image_scores(torch, fit, gt, v["keep"], win)
            smap, _, _ = _raster(torch, raw, v["viewmat"], v["K"], v["w"], v["h"], None, near, colors=sup)
            smap = smap[0, ..., 0] / alpha[..., 0].clamp_min(1e-3)
            dist = (tc - v["center"][None]).norm(dim=-1)
            j = int(dist.argmin())
            ang = math.degrees(math.acos(float((tdir[j] * v["viewmat"][2, :3]).sum().clamp(-1, 1))))
            rows.append({"name": v["name"], "psnr": round(_psnr(mse), 2), "ssim": round(float(ssim), 4),
                         "psnr_fit": round(_psnr(mse_f), 2), "ssim_fit": round(float(ssim_f), 4),
                         "kept_share": round(float(sel.float().mean()), 3),
                         "mean_support": round(float(smap[sel].mean()), 2),
                         "covered_share": round(float((alpha[..., 0][sel] > 0.5).float().mean()), 3),
                         "nearest_training_camera": {"name": tv[j]["name"],
                                                     "distance_world": round(float(dist[j]) * scale, 5),
                                                     "distance_over_scene_scale": round(float(dist[j]), 4),
                                                     "direction_apart_deg": round(ang, 2)},
                         "_gt": gt, "_fit": fit, "_pred": pred, "_support": smap, "_alpha": alpha[..., 0]})
    return rows


def _support_colours(smap, alpha):
    """Picture of support: red = one camera position, orange two, yellow three, green more; black = nothing there."""
    s = np.asarray(smap)
    img = np.zeros(s.shape + (3,), np.uint8)
    img[s >= 0.5] = (200, 40, 40)
    img[s >= 1.5] = (230, 140, 30)
    img[s >= 2.5] = (220, 210, 60)
    img[s >= 3.5] = (60, 170, 80)
    img[np.asarray(alpha) < 0.5] = 0
    return img


def write_holdout(out_dir, rows, log=print, sheet_rows=4, sheet_width=480):
    """holdout.json, one comparison picture per held-out view, and a small sheet of four."""
    from PIL import Image
    hd = os.path.join(out_dir, "holdout")
    os.makedirs(hd, exist_ok=True)
    u8 = lambda t: (t.clamp(0, 1) * 255).round().byte().cpu().numpy()
    pairs = []
    for r in rows:
        gt, fit = u8(r["_gt"]), u8(r["_fit"])
        sup = _support_colours(r["_support"].cpu().numpy(), r["_alpha"].cpu().numpy())
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", r["name"])
        Image.fromarray(np.concatenate([gt, fit, sup], axis=1)).save(os.path.join(hd, safe + ".jpg"), quality=88)
        pairs.append((gt, fit))
    pick = [pairs[int(round(k))] for k in np.linspace(0, len(pairs) - 1, min(sheet_rows, len(pairs)))] if pairs else []
    tiles = []
    for gt, fit in pick:
        h = int(round(gt.shape[0] * sheet_width / gt.shape[1]))
        row = [np.asarray(Image.fromarray(x).resize((sheet_width, h), Image.LANCZOS)) for x in (gt, fit)]
        tiles.append(np.concatenate(row, axis=1))
    if tiles:
        hmin = min(t.shape[0] for t in tiles)
        Image.fromarray(np.concatenate([t[:hmin] for t in tiles], axis=0)).save(
            os.path.join(out_dir, "holdout_sheet.jpg"), quality=85)
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    mean = lambda k: round(float(np.mean([r[k] for r in clean])), 3) if clean else None
    summary = {"pictures": len(clean), "psnr": mean("psnr"), "ssim": mean("ssim"), "psnr_fit": mean("psnr_fit"),
               "ssim_fit": mean("ssim_fit"), "mean_support": mean("mean_support"),
               "explained": "psnr/ssim: rendered with the colour correction of the picture's group, nothing of "
                            "the held-out picture used. psnr_fit/ssim_fit: after fitting 12 colour numbers on "
                            "the held-out picture itself. Masked pixels are not counted. Pictures: photo | "
                            "render | support (red 1, orange 2, yellow 3, green 4 or more camera positions)."}
    with open(os.path.join(out_dir, "holdout.json"), "w") as f:
        json.dump({"summary": summary, "views": clean}, f, indent=1)
    log("held-out pictures: %d, PSNR %.2f dB (%.2f after colour fit), SSIM %.3f (%.3f)"
        % (len(clean), summary["psnr"], summary["psnr_fit"], summary["ssim"], summary["ssim_fit"]))
    return summary


# --------------------------------------------------------------------------
# Rendering a saved model
# --------------------------------------------------------------------------

_CPU = {}


def near_plane(model):
    return float(model["meta"].get("near") or 0.01 * float(model["meta"].get("scene_scale", 1.0)))


def _cpu_kernels():
    """The same drawing rules as gsplat's, on the processor (numba). Slower, but it needs no turn on
    a GPU that others use."""
    if _CPU:
        return _CPU
    try:
        import numba
    except ImportError:
        die("drawing on the processor needs numba (pip install numba)")

    @numba.njit(parallel=True, fastmath=True, cache=True)
    def project(means, quats, scales, opac, R, t, fx, fy, cx, cy, near, w, h):
        n = means.shape[0]
        out = np.zeros((n, 6), np.float32)           # u, v, and the inverse of the 2D covariance; depth last
        box = np.zeros((n, 4), np.int32)
        ok = np.zeros(n, np.uint8)
        for i in numba.prange(n):
            o = opac[i]
            if o < 1.0 / 255.0:
                continue
            X, Y, Z = means[i, 0], means[i, 1], means[i, 2]
            x = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z + t[0]
            y = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z + t[1]
            z = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z + t[2]
            if z < near:
                continue
            qw, qx, qy, qz = quats[i, 0], quats[i, 1], quats[i, 2], quats[i, 3]
            m = 1.0 / max(np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1e-12)
            qw, qx, qy, qz = qw * m, qx * m, qy * m, qz * m
            # columns of the splat's axes, scaled, in world directions; then projected by the lens
            jxx, jxz, jyy, jyz = fx / z, -fx * x / (z * z), fy / z, -fy * y / (z * z)
            c00 = c01 = c11 = 0.0
            e0, e1, e2, e3 = 1.3 * cx / fx, 1.3 * (w - cx) / fx, 1.3 * cy / fy, 1.3 * (h - cy) / fy
            r0 = r1 = r2 = r3 = 0.0                                          # the same rule as _could_show
            for k in range(3):
                if k == 0:
                    a0, a1, a2 = 1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy)
                elif k == 1:
                    a0, a1, a2 = 2 * (qx * qy - qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qw * qx)
                else:
                    a0, a1, a2 = 2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)
                s = scales[i, k]
                b0 = s * (R[0, 0] * a0 + R[0, 1] * a1 + R[0, 2] * a2)
                b1 = s * (R[1, 0] * a0 + R[1, 1] * a1 + R[1, 2] * a2)
                b2 = s * (R[2, 0] * a0 + R[2, 1] * a1 + R[2, 2] * a2)
                r0 += (b0 + e0 * b2) ** 2
                r1 += (b0 - e1 * b2) ** 2
                r2 += (b1 + e2 * b2) ** 2
                r3 += (b1 - e3 * b2) ** 2
                p, q = jxx * b0 + jxz * b2, jyy * b1 + jyz * b2
                c00 += p * p
                c01 += p * q
                c11 += q * q
            if (-x - e0 * z > 3 * np.sqrt(r0) or x - e1 * z > 3 * np.sqrt(r1)
                    or -y - e2 * z > 3 * np.sqrt(r2) or y - e3 * z > 3 * np.sqrt(r3)):
                continue
            c00 += 0.3
            c11 += 0.3
            det = c00 * c11 - c01 * c01
            if det <= 0:
                continue
            ext = min(3.33, np.sqrt(2.0 * np.log(o * 255.0)))
            u, v = fx * x / z + cx, fy * y / z + cy
            rx, ry = ext * np.sqrt(c00), ext * np.sqrt(c11)
            if u + rx < 0 or u - rx > w or v + ry < 0 or v - ry > h:
                continue
            out[i, 0], out[i, 1], out[i, 2], out[i, 3], out[i, 4], out[i, 5] = u, v, c11 / det, -c01 / det, c00 / det, z
            box[i, 0], box[i, 1] = max(0, int(np.floor(u - rx))), min(w, int(np.ceil(u + rx)) + 1)
            box[i, 2], box[i, 3] = max(0, int(np.floor(v - ry))), min(h, int(np.ceil(v + ry)) + 1)
            ok[i] = 1
        return out, box, ok

    @numba.njit(parallel=True, fastmath=True, cache=True)
    def blend(order, geo, box, opac, cols, w, h):
        nc = cols.shape[1]
        img = np.zeros((h, w, nc), np.float32)
        left = np.ones((h, w), np.float32)
        band = 8
        for b in numba.prange((h + band - 1) // band):
            lo, hi = b * band, min(h, (b + 1) * band)
            for k in range(order.shape[0]):
                i = order[k]
                if box[i, 2] >= hi or box[i, 3] <= lo:
                    continue
                u, v, a, bb, c = geo[i, 0], geo[i, 1], geo[i, 2], geo[i, 3], geo[i, 4]
                for y in range(max(lo, box[i, 2]), min(hi, box[i, 3])):
                    dy = y + 0.5 - v
                    for x in range(box[i, 0], box[i, 1]):
                        t = left[y, x]
                        if t <= 1e-4:
                            continue
                        dx = x + 0.5 - u
                        al = opac[i] * np.exp(-0.5 * (a * dx * dx + 2 * bb * dx * dy + c * dy * dy))
                        if al < 1.0 / 255.0:
                            continue
                        al = min(al, 0.99999)
                        wgt = al * t
                        for j in range(nc):
                            img[y, x, j] += wgt * cols[i, j]
                        left[y, x] = t * (1 - al)
        return img, left

    _CPU.update(project=project, blend=blend, numba=numba)
    return _CPU


def cpu_raster(means, quats, scales, opac, cols, R, t, K, w, h, near=0.01, threads=8):
    """Draw splats on the processor. scales are sizes, opac is 0..1, cols (N, any number of channels).
    Returns the picture (H, W, channels, not divided by alpha) and alpha."""
    k = _cpu_kernels()
    k["numba"].set_num_threads(max(1, min(threads, k["numba"].get_num_threads())))
    f = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    geo, box, ok = k["project"](f(means), f(quats), f(scales), f(opac), f(R), f(t), float(K[0, 0]), float(K[1, 1]),
                                float(K[0, 2]), float(K[1, 2]), float(near), int(w), int(h))
    idx = np.nonzero(ok)[0]
    order = idx[np.argsort(geo[idx, 5], kind="stable")]
    img, left = k["blend"](order, geo, box, f(opac), f(cols), int(w), int(h))
    return img, 1.0 - left


class CpuRenderer:
    """Renderer's pictures without a GPU. View-dependent colour (sh-degree above 0) is left out."""

    def __init__(self, model):
        self.model = model
        n = len(model["means"])
        self.means, self.quats, self.scales = model["means"], model["quats"], np.exp(model["scales"])
        self.opac = 1.0 / (1.0 + np.exp(-model["opacities"].reshape(n).astype(np.float64)))
        rgb = np.maximum(0.5 + C0 * model["sh0"].reshape(n, 3), 0.0)
        self.cols = np.concatenate([rgb, model["support"].reshape(n, 1).astype(np.float32)], axis=1)
        self.near = near_plane(model)

    def render(self, K, R, t, w, h, look=None, bg=(0, 0, 0)):
        img, alpha = cpu_raster(self.means, self.quats, self.scales, self.opac, self.cols, R, t, K, w, h, self.near)
        col, sup = img[..., :3], img[..., 3]
        if look is not None:
            col = col @ np.asarray(look["A"], dtype=np.float32).T + alpha[..., None] * np.asarray(look["b"], dtype=np.float32)
        col = col + (1 - alpha[..., None]) * np.asarray(bg, dtype=np.float32) / 255.0
        sup = np.where(alpha > 0.02, sup / np.maximum(alpha, 1e-3), 0.0)
        return np.rint(np.clip(col, 0, 1) * 255).astype(np.uint8), alpha, sup

    def find_look(self, name):
        return find_look(self.model, name)

    def camera_like(self, name):
        return camera_like(self.model, name)

    def camera_from(self, spec):
        return camera_from(self.model, spec)


class Renderer:
    """Render pictures of a saved model (world units)."""

    def __init__(self, model):
        self.torch = torch = need_gpu()
        self.dev = dev = torch.device("cuda")
        self.model = model
        n = len(model["means"])
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.sp = {"means": t(model["means"]), "scales": t(model["scales"]), "quats": t(model["quats"]),
                   "opacities": t(model["opacities"]).reshape(n), "sh0": t(model["sh0"]).reshape(n, 1, 3),
                   "shN": t(model["shN"]).reshape(n, -1, 3)}
        self.support = t(model["support"]).reshape(n, 1)
        self.deg = int(model["meta"].get("sh_degree", 0))
        self.near = near_plane(model)

    def render(self, K, R, t, w, h, look=None, bg=(0, 0, 0)):
        """Returns colour (H, W, 3, uint8), alpha (H, W, float) and support (H, W, float)."""
        torch = self.torch
        vm = np.eye(4)
        vm[:3, :3], vm[:3, 3] = R, t
        vm = torch.tensor(vm, dtype=torch.float32, device=self.dev)
        Kt = torch.tensor(np.asarray(K, dtype=np.float64).reshape(3, 3), dtype=torch.float32, device=self.dev)
        with torch.no_grad():
            col, alpha, _ = _raster(torch, self.sp, vm, Kt, w, h, self.deg, self.near)
            sup, _, _ = _raster(torch, self.sp, vm, Kt, w, h, None, self.near, colors=self.support)
            col, alpha = col[0], alpha[0]
            if look is not None:
                A = torch.tensor(look["A"], dtype=torch.float32, device=self.dev)
                b = torch.tensor(look["b"], dtype=torch.float32, device=self.dev)
                col = col @ A.T + alpha * b
            col = col + (1 - alpha) * torch.tensor(bg, dtype=torch.float32, device=self.dev) / 255.0
            sup = sup[0, ..., 0] / alpha[..., 0].clamp_min(1e-3)
            sup = torch.where(alpha[..., 0] > 0.02, sup, torch.zeros_like(sup))
        return ((col.clamp(0, 1) * 255).round().byte().cpu().numpy(), alpha[..., 0].cpu().numpy(),
                sup.cpu().numpy())

    find_look = CpuRenderer.find_look
    camera_like = CpuRenderer.camera_like
    camera_from = CpuRenderer.camera_from


def find_look(model, name):
    app = model["meta"].get("appearance", {})
    for table in (app.get("images", {}), app.get("groups", {})):
        if name in table:
            return table[name]
    die("no colour correction called %r in this model (picture names and group names are accepted)" % name)


def camera_like(model, name):
    for c in model["meta"].get("cameras", []):
        if c["name"] == name:
            return (np.array(c["K"]).reshape(3, 3), np.array(c["R"]).reshape(3, 3), np.array(c["t"]), c["w"], c["h"])
    die("no camera called %r in this model" % name)


def camera_from(model, spec):
    """A camera from a dict: pos, dir or look_at, up, size, and fov / focal_mm (+ sensor_mm) / focal_px."""
    if spec.get("like"):
        K, R, t, w, h = camera_like(model, spec["like"])
        if spec.get("size"):
            w2, h2 = spec["size"]
            K = K.copy()
            K[0] *= w2 / w
            K[1] *= h2 / h
            w, h = w2, h2
        return K, R, t, int(w), int(h)
    if spec.get("pos") is None:
        die("a camera needs a position (--pos) or a picture to copy (--like)")
    w, h = [int(x) for x in (spec.get("size") or (1280, 720))]
    pos = np.array(spec["pos"], dtype=np.float64)
    if spec.get("look_at") is not None:
        direction = np.array(spec["look_at"], dtype=np.float64) - pos
    elif spec.get("dir") is not None:
        direction = np.array(spec["dir"], dtype=np.float64)
    else:
        die("a camera needs a direction (--dir) or a point to look at (--look-at)")
    if np.linalg.norm(direction) < 1e-12:
        die("the camera direction has no length")
    up = spec.get("up") or model["meta"].get("up") or [0.0, 0.0, 1.0]
    R, t = look_at_pose(pos, direction, up)
    f = lens_to_focal_px(w, spec.get("fov"), spec.get("focal_mm"), spec.get("sensor_mm") or 36.0, spec.get("focal_px"))
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    return K, R, t, w, h


def _save_render(path, rgb, alpha, sup, alpha_out=None, support_out=None):
    from PIL import Image
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(rgb).save(path)
    if alpha_out:
        Image.fromarray((np.clip(alpha, 0, 1) * 255).round().astype(np.uint8)).save(alpha_out)
    if support_out:
        Image.fromarray(np.clip(np.rint(sup * 17), 0, 255).astype(np.uint8)).save(support_out)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def _train_args(p):
    p.add_argument("model", help="COLMAP model folder")
    p.add_argument("images", help="folder of the pictures named in the model")
    p.add_argument("-o", "--out", required=True, help="output folder")
    p.add_argument("--masks", help="folder of masks (white = room, black = ignore)")
    p.add_argument("--mask-keep", choices=["white", "black"], default="white", help="which mask colour is trained on")
    p.add_argument("--mask-grow", type=int, default=0, help="grow the ignored area by this many pixels")
    p.add_argument("--width", type=int, help="resize pictures to this width before training")
    p.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    p.add_argument("--max-minutes", type=float, default=0.0, help="stop training after this long (0 = no limit)")
    p.add_argument("--max-splats", type=int, default=DEFAULTS["max_splats"])
    p.add_argument("--sh-degree", type=int, default=0, choices=[0, 1, 2, 3],
                   help="colour that changes with viewing direction (0 = none, the honest choice for few viewpoints)")
    p.add_argument("--strategy", choices=["mcmc", "default"], default="mcmc")
    p.add_argument("--holdout", default=None, help="none | every:K | match:REGEX | list:FILE")
    p.add_argument("--group-regex", help="regular expression on the picture name; group 1 is the group")
    p.add_argument("--reference", help="pictures matching this define the room's own colours")
    p.add_argument("--no-appearance", action="store_true", help="no per-picture colour correction")
    p.add_argument("--angle", type=float, default=DEFAULTS["angle"], help="degrees apart to count as two positions")
    p.add_argument("--min-frac", type=float, default=DEFAULTS["min_frac"])
    p.add_argument("--keep-unseen", action="store_true", help="keep splats that no picture saw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depths", help="folder written by evsplat.py depths: estimated distances guide where things are put")
    p.add_argument("--depth-weight", type=float, default=DEFAULTS["depth_weight"])
    p.add_argument("--spread-weight", type=float, default=DEFAULTS["spread_weight"], help="press what one pixel shows together at "
                   "one distance (try 0.05). Without it a plain wall can be a cloud of faint splats that only looks like a wall "
                   "from where it was filmed, and has gaps from everywhere else. Only with --sh-degree 0")
    p.add_argument("--weight", action="append", metavar="REGEX=W", help="pictures whose name matches are shown W times as often in "
                   "the training (for cameras whose place is less sure: 0.3; 0 = never); may be given more than once")
    p.add_argument("--near", type=float, default=0.0, help="nothing closer to a camera than this is drawn (units of the "
                   "solve; default a hundredth of the scene's size). In a solve in metres, 0.2 is sensible")
    p.add_argument("--clear-cameras", type=float, default=0.0, help="after training, remove splats closer than this to a camera")
    p.add_argument("--refine-poses", action="store_true", help="let the training correct the cameras by small amounts: "
                   "each time a picture is shown, at most 0.002 degrees and 0.00003 of the scene's size in each direction")
    p.add_argument("--turn-minutes", type=float, default=0.0, help="stop after this long, write OUT/checkpoint.pt and leave "
                   "with exit code 75; run the same command again to go on (for a GPU shared with others)")


def cmd_train(a, default_holdout="none"):
    why = gpu_problem()
    if why:
        die(why)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    scene = load_scene(a.model, a.images, a.masks, a.width, a.mask_keep, a.mask_grow, a.group_regex)
    if a.depths:
        load_depths(scene, a.depths)
    cfg = config(steps=a.steps, max_minutes=a.max_minutes, max_splats=a.max_splats, sh_degree=a.sh_degree,
                 strategy=a.strategy, holdout=a.holdout or default_holdout, reference=a.reference,
                 appearance=not a.no_appearance, angle=a.angle, min_frac=a.min_frac, keep_unseen=a.keep_unseen,
                 seed=a.seed, near=a.near, clear_cameras=a.clear_cameras, refine_poses=a.refine_poses,
                 turn_minutes=a.turn_minutes, checkpoint=os.path.join(a.out, "checkpoint.pt") if a.turn_minutes else None,
                 depth_weight=a.depth_weight if a.depths else 0.0, weights=parse_weights(a.weight),
                 spread_weight=a.spread_weight)
    model, report = train_room(scene, cfg)
    if report["unfinished"]:                     # something to look at while the next turn is awaited
        early = os.path.join(a.out, "preview")
        os.makedirs(early, exist_ok=True)
        save_model(os.path.join(early, "model.npz"), model)
        rows = report.pop("holdout", None)
        if rows:
            report["holdout_summary"] = write_holdout(early, rows)
        with open(os.path.join(early, "train.json"), "w") as f:
            json.dump(report, f, indent=1)
        sys.exit(TURN_OVER)
    save_model(os.path.join(a.out, "model.npz"), model)
    export_model(model, ply=os.path.join(a.out, "room.ply"))
    rows = report.pop("holdout", None)
    if rows is not None:
        report["holdout_summary"] = write_holdout(a.out, rows)
    report["settings"] = dict(vars(cfg), model=os.path.abspath(a.model), images=os.path.abspath(a.images),
                              masks=os.path.abspath(a.masks) if a.masks else None, width=a.width)
    report["total_seconds"] = round(time.time() - t0, 1)
    report["coverage"] = {k: v for k, v in coverage_summary(model).items() if k != "grid"}
    with open(os.path.join(a.out, "train.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("done in %.0f s: %d splats, %.1f steps a second, %.1f GB of GPU memory; results in %s"
          % (report["total_seconds"], report["splats"], report["steps_per_second"], report["gpu_memory_gb"], a.out))


def cmd_render(a):
    r = (CpuRenderer if a.cpu else Renderer)(load_model(a.model))
    look = r.find_look(a.look) if a.look else None
    if a.cameras:
        with open(a.cameras, "r", encoding="utf-8") as f:
            specs = json.load(f)
        os.makedirs(a.out, exist_ok=True)
        for k, spec in enumerate(specs):
            K, R, t, w, h = r.camera_from(spec)
            lk = r.find_look(spec["look"]) if spec.get("look") else look
            rgb, alpha, sup = r.render(K, R, t, w, h, lk, a.bg)
            name = spec.get("name") or "%05d" % k
            _save_render(os.path.join(a.out, name + ".png"), rgb, alpha, sup,
                         os.path.join(a.out, name + ".alpha.png") if a.alpha_out else None,
                         os.path.join(a.out, name + ".support.png") if a.support_out else None)
        print("rendered %d pictures into %s" % (len(specs), a.out))
        return
    spec = {"like": a.like, "pos": a.pos, "dir": a.dir, "look_at": a.look_at, "up": a.up, "size": a.size,
            "fov": a.fov, "focal_mm": a.focal_mm, "sensor_mm": a.sensor_mm, "focal_px": a.focal_px}
    K, R, t, w, h = r.camera_from(spec)
    rgb, alpha, sup = r.render(K, R, t, w, h, look, a.bg)
    _save_render(a.out, rgb, alpha, sup, a.alpha_out, a.support_out)
    seen = alpha > 0.5
    print("wrote %s (%dx%d); %.0f%% of the picture shows the room; mean support there %.1f camera positions"
          % (a.out, w, h, 100 * seen.mean(), float(sup[seen].mean()) if seen.any() else 0.0))


def cmd_export(a):
    model = load_model(a.model)
    if not (a.ply or a.splat):
        a.ply = os.path.join(a.model if os.path.isdir(a.model) else os.path.dirname(a.model), "room.ply")
    export_model(model, a.ply, a.splat, a.support_property, a.min_support)


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cmd_move(a):
    """Apply a similarity from a JSON file (scale, rotation, shift; also below "transform")."""
    j = _read_json(a.transform)
    j = j.get("transform", j)
    model = move_model(load_model(a.model), np.array(j["rotation"]), float(j["scale"]), np.array(j["shift"]))
    os.makedirs(a.out, exist_ok=True)
    save_model(os.path.join(a.out, "model.npz"), model)
    export_model(model, ply=os.path.join(a.out, "room.ply"), support_property="support")


def cmd_tidy(a):
    model = load_model(a.model)
    displays = []
    for p in a.display or []:
        j = _read_json(p)
        j = j.get("display", j) if isinstance(j, dict) else j
        displays.append(np.array(j["corners"] if isinstance(j, dict) else j, dtype=float))
    model, notes = tidy_room(model, displays, a.min_opacity, a.min_trust, a.fade, a.display_front, a.display_back,
                             clear_cameras=a.clear_cameras, box=a.box, free_view=a.free_view)
    os.makedirs(a.out, exist_ok=True)
    save_model(os.path.join(a.out, "model.npz"), model)
    export_model(model, ply=os.path.join(a.out, "room.ply"), splat=os.path.join(a.out, "room.splat"), support_property="support")
    notes["up"] = model["meta"].get("up")
    with open(os.path.join(a.out, "room.json"), "w") as f:
        json.dump(notes, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description="The static room as Gaussian splats.",
                                 epilog="See the top of this file for the details.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("setup", help="check the GPU, PyTorch and gsplat; build gsplat's CUDA part")
    p.add_argument("--rebuild", action="store_true", help="build again even when a built library is in place")
    _train_args(sub.add_parser("train", help="train the room from a COLMAP model, pictures and masks"))
    _train_args(sub.add_parser("holdout", help="train with some pictures left out, then compare them"))
    p = sub.add_parser("depths", help="estimate distances from single pictures, fitted to the solved points")
    p.add_argument("model", help="COLMAP model folder")
    p.add_argument("images", help="folder of the pictures named in the model")
    p.add_argument("-o", "--out", required=True, help="folder for one .npy a picture and depths.json")
    p.add_argument("--width", type=int, help="picture width used in training")
    p.add_argument("--weights", default=DEPTH_MODEL, help="name or folder of the depth model (default: %(default)s, Apache-2.0)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--gpu", action="store_true", help="use the GPU")
    p = sub.add_parser("render", help="render any camera")
    p.add_argument("model", help="output folder of train, a model.npz, or a splat PLY")
    p.add_argument("-o", "--out", required=True, help="picture to write (a folder with --cameras)")
    p.add_argument("--pos", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--dir", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--look-at", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--up", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--size", type=int, nargs=2, metavar=("W", "H"))
    p.add_argument("--fov", type=float, help="horizontal field of view in degrees")
    p.add_argument("--focal-mm", type=float)
    p.add_argument("--sensor-mm", type=float, default=36.0, help="sensor width for --focal-mm")
    p.add_argument("--focal-px", type=float)
    p.add_argument("--like", help="copy position and lens from this picture of the model")
    p.add_argument("--look", help="apply the colour correction of this picture or group")
    p.add_argument("--cameras", help="JSON list of cameras: name, pos, dir or look_at, up, size, fov ...")
    p.add_argument("--bg", type=int, nargs=3, default=(0, 0, 0), metavar=("R", "G", "B"))
    p.add_argument("--alpha-out", help="also write how much of each pixel the room covers")
    p.add_argument("--support-out", help="also write the support of each pixel (grey = 17 x count)")
    p.add_argument("--cpu", action="store_true", help="draw on the processor (needs numba, no GPU)")
    p = sub.add_parser("export", help="write the PLY and the compact file")
    p.add_argument("model")
    p.add_argument("--ply", help="standard splat PLY to write")
    p.add_argument("--splat", help="compact 32-byte-a-splat file to write")
    p.add_argument("--support-property", help="add the support count to the PLY as a float property of this name")
    p.add_argument("--min-support", type=int, default=0, help="leave out splats seen from fewer positions")
    p = sub.add_parser("move", help="carry a room into another space (another solve, metres)")
    p.add_argument("model")
    p.add_argument("transform", help='JSON: {"scale": s, "rotation": [[..],[..],[..]], "shift": [x, y, z]}: new = s R old + shift')
    p.add_argument("-o", "--out", required=True, help="folder for model.npz and room.ply")
    p = sub.add_parser("tidy", help="clean a trained room for showing: display surface, faint and unbacked splats")
    p.add_argument("model")
    p.add_argument("-o", "--out", required=True, help="folder for model.npz, room.ply, room.splat, room.json and side files")
    p.add_argument("--display", action="append", metavar="JSON", help="file with the display's four corners (top left, top "
                   "right, bottom right, bottom left): smears there are replaced by a clean flat surface, marked as not filmed")
    p.add_argument("--display-front", type=float, default=0.25, help="clear this far in front of the display")
    p.add_argument("--display-back", type=float, default=0.10, help="and this far behind its surface")
    p.add_argument("--free-view", metavar="REGEX", help="with --display: nothing stood between the display and the cameras of the "
                   "pictures named like this, so splats found there are in the wrong place and are left out. The training cannot "
                   "notice them, because the display is masked")
    p.add_argument("--clear-cameras", type=float, default=0.0, help="leave out splats closer than this to a training camera: "
                   "a haze just in front of a lens is never part of the room")
    p.add_argument("--min-opacity", type=float, default=0.0, help="leave out fainter splats")
    p.add_argument("--min-trust", type=float, default=0.0, help="leave out splats the pictures back less than this")
    p.add_argument("--box", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"), help="leave out everything "
                   "outside this box, such as reflections that stand behind a window (units of the solve)")
    p.add_argument("--fade", action="store_true", help="multiply every splat's opacity by its trust")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)      # progress shows in a log file as it happens
    except Exception:
        pass
    if a.cmd == "setup":
        cmd_setup(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "holdout":
        cmd_train(a, default_holdout="every:8")
    elif a.cmd == "render":
        cmd_render(a)
    elif a.cmd == "export":
        cmd_export(a)
    elif a.cmd == "depths":
        cmd_depths(a)
    elif a.cmd == "move":
        cmd_move(a)
    elif a.cmd == "tidy":
        cmd_tidy(a)


if __name__ == "__main__":
    main()
