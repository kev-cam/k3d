#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test blender/k3d_scene.py and blender/k3d_render.py with made-up inputs.

A small room is generated as Gaussian splats, with coloured balls at known places, a wall display
showing two slides, two cameras (both rotated; one with an off-centre lens, one that pans and zooms),
a short sound file and an event timeline. The scene is built and rendered without a display, and each
ball must land on the pixel that plain projection predicts, within half a pixel.

  python3 tests/test_blender.py [--keep]

Blender is looked for in $K3D_BLENDER, /opt/k3d/blender/blender, then the PATH. Without it: SKIP.
Needs numpy and Pillow; ffmpeg for the video and recording checks. Everything runs on the CPU.
Takes two to three minutes, longer on a busy machine.
"""
import gzip, json, math, os, shutil, struct, subprocess, sys, tempfile, time, wave
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(HERE), "blender")
C0 = 0.28209479177387814
SAMPLES = 32                                            # Cycles samples per pixel: enough for 0.2 px here
FAILED = []


def check(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        FAILED.append(what)
    return ok


def find_blender():
    for p in (os.environ.get("K3D_BLENDER"), "/opt/k3d/blender/blender", shutil.which("blender")):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


# ----------------------------------------------------------------------------- plain geometry (the test's own)

def rot_axis(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(deg)
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def quat_of(R):
    """w, x, y, z"""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def rot_of(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def look(C, target, roll_deg, up=(0, 0, 1)):
    """World-to-camera rotation: x right, y down, z forward; positive roll turns the picture clockwise."""
    z = np.asarray(target, float) - np.asarray(C, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    a = math.radians(roll_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return Rz @ np.stack([x, y, z])


def project(X, C, R, fx, fy, cx, cy):
    """Pixel of a world point; (0,0) is the top-left corner of the picture. Also the depth."""
    p = R @ (np.asarray(X, float) - np.asarray(C, float))
    return np.array([fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy]), p[2]


# ----------------------------------------------------------------------------- the made-up event

SIZE = (6.0, 5.0, 3.0)                                  # the room, metres, z up ("true" space)
# true = S * R0 @ solve + T0 : the solve's coordinates are turned, shifted and of another size
S, R0, T0 = 2.5, rot_axis([0.3, -0.5, 0.8], 67.0), np.array([1.0, -2.0, 0.5])
WORLD = np.eye(4)
WORLD[:3, :3], WORLD[:3, 3] = S * R0, T0


def to_solve(X):
    return (np.asarray(X, float) - T0) @ R0 / S            # R0^T (X - T0) / S, for rows


MARKERS = {"red": ((2.0, 3.5, 1.2), (1, 0, 0)), "green": ((3.2, 4.2, 1.6), (0, 1, 0)),
           "blue": ((4.0, 3.0, 0.9), (0, 0, 1)), "yellow": ((2.8, 4.6, 0.7), (1, 1, 0)),
           "cyan": ((1.6, 4.4, 2.0), (0, 1, 1))}
MARKER_SIGMA = 0.025
DISPLAY = np.array([[2.0, 4.98, 2.0], [3.6, 4.98, 2.0], [3.6, 4.98, 1.1], [2.0, 4.98, 1.1]])   # TL TR BR BL
SPOT_UV = (0.25, 0.30)                                  # magenta square on every slide: from left, from top
SLIDE_GREY = {1: 0.80, 2: 0.40}
SLIDE_TIMES = [(1.0, 1), (5.0, 2), (9.0, None)]

CAM_A = {"name": "A", "w": 960, "h": 540, "C": (1.0, 0.8, 1.5),
         "keys": [(0.0, (3.2, 4.6, 1.3), 8.0, 700.0)], "aspect": 1.0, "cx": 422.4, "cy": 307.8}
CAM_B = {"name": "B", "w": 640, "h": 480, "C": (5.2, 1.0, 2.2),
         "keys": [(2.0, (2.9, 4.1, 1.3), -5.0, 520.0), (4.0, (2.5, 3.8, 1.2), 0.0, 640.0), (6.0, (3.0, 4.0, 1.4), 4.0, 760.0)],
         "aspect": 1.02, "cx": 330.0, "cy": 225.0}       # aspect = fy / fx: pixels that are not square


def cam_pose(cam, t):
    """The camera at time t in true space, by the documented rule: between solved poses the rotation
    quaternion and the lens go linearly."""
    ks = cam["keys"]
    R = [look(cam["C"], k[1], k[2]) for k in ks]
    if t <= ks[0][0] or len(ks) == 1:
        Rt, f = R[0], ks[0][3]
    elif t >= ks[-1][0]:
        Rt, f = R[-1], ks[-1][3]
    else:
        i = max(j for j in range(len(ks) - 1) if ks[j][0] <= t)
        a = (t - ks[i][0]) / (ks[i + 1][0] - ks[i][0])
        q0, q1 = quat_of(R[i]), quat_of(R[i + 1])
        if q0 @ q1 < 0:
            q1 = -q1
        Rt, f = rot_of((1 - a) * q0 + a * q1), (1 - a) * ks[i][3] + a * ks[i + 1][3]
    return np.array(cam["C"]), Rt, f, f * cam["aspect"], cam["cx"], cam["cy"]


def room_splats(spacing):
    """Grey checkered box as flat splats (true space). -> pos, rgb, scale, R (per splat 3x3), alpha"""
    sx, sy, sz = SIZE
    faces = [((0, 0, 0), (sx, 0, 0), (0, sy, 0), (0, 0, 1)), ((0, 0, sz), (sx, 0, 0), (0, sy, 0), (0, 0, -1)),
             ((0, 0, 0), (sx, 0, 0), (0, 0, sz), (0, 1, 0)), ((0, sy, 0), (sx, 0, 0), (0, 0, sz), (0, -1, 0)),
             ((0, 0, 0), (0, sy, 0), (0, 0, sz), (1, 0, 0)), ((sx, 0, 0), (0, sy, 0), (0, 0, sz), (-1, 0, 0))]
    P, C, Sc, Rs = [], [], [], []
    for fi, (o, u, v, nrm) in enumerate(faces):
        o, u, v, nrm = (np.array(a, float) for a in (o, u, v, nrm))
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        nu, nv = int(round(lu / spacing)), int(round(lv / spacing))
        A, B = np.meshgrid((np.arange(nu) + 0.5) / nu, (np.arange(nv) + 0.5) / nv, indexing="ij")
        pts = (o + A[..., None] * u + B[..., None] * v).reshape(-1, 3)
        grey = (wall_grey(fi, A * lu, B * lv)).reshape(-1)
        R = np.stack([u / lu, v / lv, nrm], axis=1)
        if np.linalg.det(R) < 0:
            R[:, 1] = -R[:, 1]
        n = len(pts)
        P.append(pts); C.append(np.repeat(grey[:, None], 3, 1))
        Sc.append(np.tile([lu / nu * 0.6, lv / nv * 0.6, spacing * 0.05], (n, 1)))
        Rs.append(np.tile(R, (n, 1, 1)))
    return np.concatenate(P), np.concatenate(C), np.concatenate(Sc), np.concatenate(Rs), None


def wall_grey(face, a, b):
    """Brightness of the wall pattern: 1 m squares, two greys per wall."""
    return 0.20 + 0.04 * face + 0.14 * ((np.floor(a) + np.floor(b)) % 2)


def write_3dgs_ply(path, pos, rgb, scale, quat, alpha):
    """The usual splat layout, plus one extra number per splat ("support") as other tools add."""
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "support"]
    arr = np.zeros(len(pos), dtype=[(k, "<f4") for k in names])
    arr["support"] = np.arange(len(pos)) % 16
    arr["x"], arr["y"], arr["z"] = pos.T
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = ((rgb - 0.5) / C0).T
    arr["opacity"] = np.log(alpha / (1 - alpha))
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = np.log(scale).T
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = quat.T
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(pos)).encode())
        for k in names:
            f.write(("property float %s\n" % k).encode())
        f.write(b"end_header\n")
        f.write(arr.tobytes())


def write_spz(path, pos, rgb, scale, quat, alpha):
    """.spz version 2 of the same splats. The format is y-up: (x, y, z) of the .ply becomes (x, -y, -z)."""
    def u8(x):
        return np.clip(np.round(x), 0, 255).astype(np.uint8)
    n, frac = len(pos), 12
    flip = np.array([1.0, -1.0, -1.0])
    fixed = np.round(pos * flip * (1 << frac)).astype(np.int64) & 0xFFFFFF
    pb = np.stack([fixed & 255, (fixed >> 8) & 255, (fixed >> 16) & 255], axis=-1).astype(np.uint8)
    q = quat[:, [1, 2, 3, 0]] * np.array([1.0, -1.0, -1.0, 1.0])       # x y z w, turned with the axes
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 3] < 0] *= -1
    body = (struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, frac, 0, 0) + pb.tobytes() + u8(alpha * 255).tobytes()
            + u8(((rgb - 0.5) / C0) * (0.15 * 255) + 0.5 * 255).tobytes() + u8((np.log(scale) + 10) * 16).tobytes()
            + u8(q[:, :3] * 127.5 + 127.5).tobytes())
    with open(path, "wb") as f:
        f.write(gzip.compress(body, 1))


def make_inputs(d, spacing=0.1):
    from PIL import Image
    # room (true space) -> solve space
    pos, rgb, scale, R, _ = room_splats(spacing)
    alpha = np.full(len(pos), 0.97)
    for name, (X, col) in MARKERS.items():
        pos = np.vstack([pos, X]); rgb = np.vstack([rgb, col])
        scale = np.vstack([scale, [MARKER_SIGMA] * 3]); R = np.concatenate([R, np.eye(3)[None]])
        alpha = np.append(alpha, 0.995)
    quat = np.array([quat_of(R0.T @ r) for r in R])
    args = (to_solve(pos).astype(np.float32), rgb, scale / S, quat, alpha)
    write_3dgs_ply(os.path.join(d, "room.ply"), *args)
    write_spz(os.path.join(d, "room.spz"), *args)

    # camera solve: cameras.json and a COLMAP text model
    sd = os.path.join(d, "solve")
    os.makedirs(sd)
    cj = {"version": 1, "world": {"matrix": WORLD.tolist()}, "cameras": []}
    cams_txt, imgs_txt, iid = [], [], 0
    for ci, cam in enumerate((CAM_A, CAM_B)):
        poses = []
        for (t, _, _, _) in cam["keys"]:
            C, Rt, fx, fy, cx, cy = cam_pose(cam, t)
            q = quat_of(Rt @ R0)                            # world-to-camera, from solve space
            Cs = to_solve(C)
            poses.append({"t": t, "q": q.tolist(), "position": Cs.tolist(), "fx": fx, "fy": fy})
            iid += 1
            tv = -rot_of(q) @ Cs
            imgs_txt.append("%d %s %s %d %s_%06.2f.jpg\n\n" % (iid, " ".join("%.12g" % v for v in q),
                                                               " ".join("%.12g" % v for v in tv), ci + 1, cam["name"], t))
        cj["cameras"].append({"name": cam["name"], "width": cam["w"], "height": cam["h"], "cx": cam["cx"], "cy": cam["cy"],
                              "files": ["cam%s.MTS" % cam["name"]], "poses": poses})
        cams_txt.append("%d PINHOLE %d %d %.6f %.6f %.6f %.6f\n" % (ci + 1, cam["w"], cam["h"], poses[0]["fx"], poses[0]["fy"], cam["cx"], cam["cy"]))
    json.dump(cj, open(os.path.join(sd, "cameras.json"), "w"), indent=1)
    open(os.path.join(sd, "cameras.txt"), "w").write("# made for a test\n" + "".join(cams_txt))
    open(os.path.join(sd, "images.txt"), "w").write("# made for a test\n" + "".join(imgs_txt))
    rng = np.random.default_rng(3)
    sparse = rng.uniform([0, 0, 0], SIZE, (300, 3))
    with open(os.path.join(sd, "points3D.txt"), "w") as f:
        for i, X in enumerate(to_solve(sparse)):
            f.write("%d %.9g %.9g %.9g 200 180 160 0.5\n" % (i + 1, X[0], X[1], X[2]))

    # the same solve as a COLMAP binary model, in sparse/0, with no cameras.json
    bd = os.path.join(d, "solve_bin", "sparse", "0")
    os.makedirs(bd)
    with open(os.path.join(bd, "cameras.bin"), "wb") as f:
        f.write(struct.pack("<Q", 2))
        for line in cams_txt:
            p = line.split()
            f.write(struct.pack("<iiQQ4d", int(p[0]), 1, int(p[2]), int(p[3]), *[float(v) for v in p[4:8]]))
    with open(os.path.join(bd, "images.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(imgs_txt)))
        for line in imgs_txt:
            p = line.split()
            f.write(struct.pack("<i7di", int(p[0]), *[float(v) for v in p[1:8]], int(p[8])) + p[9].encode() + b"\0")
            f.write(struct.pack("<Q2dq", 1, 10.0, 20.0, -1))               # one 2D point, to be skipped
    with open(os.path.join(bd, "points3D.bin"), "wb") as f:
        f.write(struct.pack("<Q", len(sparse)))
        for i, X in enumerate(to_solve(sparse)):
            f.write(struct.pack("<Q3d3BdQ", i + 1, *X, 200, 180, 160, 0.5, 1) + struct.pack("<ii", 1, 0))

    # the balls as small cubes: a mesh .ply with vertex colours, and an .obj with materials
    h = 0.03
    corners = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    with open(os.path.join(d, "cubes.ply"), "w") as fp, open(os.path.join(d, "cubes.obj"), "w") as fo, \
            open(os.path.join(d, "cubes.mtl"), "w") as fm:
        fp.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\n"
                 "property list uchar int vertex_indices\nend_header\n" % (8 * len(MARKERS), 6 * len(MARKERS)))
        fo.write("mtllib cubes.mtl\n")
        faces = []
        for k, (name, (X, col)) in enumerate(MARKERS.items()):
            fm.write("newmtl %s\nKd %d %d %d\n" % (name, *col))
            fo.write("usemtl %s\n" % name)
            for v in to_solve(np.array(X) + corners):
                fp.write("%.7f %.7f %.7f %d %d %d\n" % (*v, *[255 * c for c in col]))
                fo.write("v %.7f %.7f %.7f\n" % tuple(v))
            for q in quads:
                faces.append("4 %d %d %d %d\n" % tuple(8 * k + i for i in q))
                fo.write("f %d %d %d %d\n" % tuple(8 * k + i + 1 for i in q))
        fp.write("".join(faces))

    # slides
    sl = os.path.join(d, "deck")
    os.makedirs(sl)
    w, h = 320, 180
    for k, g in SLIDE_GREY.items():
        im = np.full((h, w, 3), round(g * 255), np.uint8)
        u, v = int(SPOT_UV[0] * w), int(SPOT_UV[1] * h)
        im[v - 12:v + 12, u - 12:u + 12] = (255, 0, 255)
        Image.fromarray(im).save(os.path.join(sl, "Page-%02d.png" % k))
    json.dump({"display": {"corners": to_solve(DISPLAY).tolist()},
               "slides": [{"t": t, "image": ("deck/Page-%02d.png" % k) if k else None} for t, k in SLIDE_TIMES]},
              open(os.path.join(d, "slides.json"), "w"), indent=1)

    # sound and the event's clock
    with wave.open(os.path.join(d, "ref.wav"), "wb") as wv:
        wv.setnchannels(1); wv.setsampwidth(2); wv.setframerate(8000)
        wv.writeframes((np.sin(np.arange(12 * 8000) * 2 * math.pi * 440 / 8000) * 8000).astype("<i2").tobytes())
    vid = {"codec_type": "video", "width": 1920, "height": 1080, "avg_frame_rate": "30000/1001"}
    ev = {"version": 2, "reference": os.path.join(d, "ref.wav"), "cameras": [
        {"file": os.path.join(d, "ref.wav"), "duration": 12.0, "start": None, "video": None, "video_start": None,
         "audio_start": None, "sync": {"ok": True, "offset": 0.0, "rate": 1.0, "clip_offset": 0.0}},
        {"file": os.path.join(d, "camA.MTS"), "duration": 9.0, "start": 0.45, "video": vid, "video_start": 0.5,
         "audio_start": 0.45, "picture": {"measured": True, "offset": 0.02}, "sync": {"ok": True, "offset": 1.0, "rate": 1.00001, "clip_offset": 1.5}},
        {"file": os.path.join(d, "camB.MTS"), "duration": 8.0, "start": 100.2, "video": vid, "video_start": 100.25,
         "audio_start": 100.2, "sync": {"ok": True, "offset": -98.0, "rate": 0.99999, "clip_offset": 2.25}}]}
    json.dump(ev, open(os.path.join(d, "event.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- looking at the pictures

def load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB")).astype(float) / 255.0


def weight_for(colour, im, mix="linear"):
    """How much of one pure colour each pixel carries; grey scores 0. Worked out in linear light,
    because that is where Blender mixes a half-clear ball with what is behind it: the weight is then
    the ball's own opacity, whatever grey lies behind. (With --mix display the mixing is in the
    picture's own values.)"""
    lin = im if mix == "display" else np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    R, G, B = lin[..., 0], lin[..., 1], lin[..., 2]
    sat = {"red": R - np.maximum(G, B), "green": G - np.maximum(R, B), "blue": B - np.maximum(R, G),
           "yellow": np.minimum(R, G) - B, "cyan": np.minimum(G, B) - R, "magenta": np.minimum(R, B) - G}[colour]
    return np.clip(sat - 0.1, 0, None)


def centroid(colour, im, mix="linear"):
    w = weight_for(colour, im, mix)
    tot = w.sum()
    if tot < 2.0:
        return None, tot
    ys, xs = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    return np.array([(w * (xs + 0.5)).sum() / tot, (w * (ys + 0.5)).sum() / tot]), tot


def check_markers(im, pose, label, skip=(), mix="linear"):
    C, R, fx, fy, cx, cy = pose
    h, w = im.shape[:2]
    seen, worst = 0, 0.0
    for name, (X, _) in MARKERS.items():
        uv, depth = project(X, C, R, fx, fy, cx, cy)
        sig = fx * MARKER_SIGMA / depth
        m = 3.5 * sig + 2
        if name in skip or depth <= 0 or not (m < uv[0] < w - m and m < uv[1] < h - m):
            continue
        got, tot = centroid(name, im, mix)
        if got is None:
            check(False, "%s: %s ball not found (expected at %.1f, %.1f)" % (label, name, uv[0], uv[1]))
            continue
        err = float(np.linalg.norm(got - uv))
        seen += 1
        worst = max(worst, err)
        check(err < 0.5, "%s: %s ball at (%.2f, %.2f), expected (%.2f, %.2f), off by %.3f px"
              % (label, name, got[0], got[1], uv[0], uv[1], err))
    check(seen >= 3, "%s: %d balls in view (need 3 or more); worst error %.3f px" % (label, seen, worst))


def read_ply(path):
    """Vertices of a binary .ply whose properties are all floats."""
    with open(path, "rb") as f:
        names, n = [], 0
        while True:
            p = f.readline().decode().split()
            if p[0] == "element":
                n = int(p[2])
            elif p[0] == "property":
                names.append(p[2])
            elif p[0] == "end_header":
                break
        return np.fromfile(f, np.dtype([(k, "<f4") for k in names]), n)


def pixel(im, uv, r=2):
    x, y = int(uv[0]), int(uv[1])
    return im[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].reshape(-1, 3).mean(0)


# ----------------------------------------------------------------------------- run

def run_blender(blender, script, args, log):
    cmd = [blender, "-b", "--factory-startup", "-P", os.path.join(TOOLS, script), "--"] + [str(a) for a in args]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "8"})
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n" + r.stdout + r.stderr + "\n")
    ok = r.returncode == 0 and "ERROR" not in r.stdout and "Traceback" not in (r.stdout + r.stderr)
    if not ok:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-25:])
        print("---- %s failed (exit %d):\n%s\n----" % (script, r.returncode, tail))
    return ok, time.time() - t


def picture_depth_and_person(blender, d, log):
    """A real picture on its own depth, a person cut out of a recording at their real place, a camera move in the scene.
    Camera F (distorting lens) looks along y. Its picture: grey, with a green dot on something 4 m away (left half) and a
    blue dot 8 m away (right half). The person is a red square that moves 4 pixels a frame, filmed by F, standing 3 m away."""
    from PIL import Image
    w, h, f, k1, C = 640, 360, 600.0, 0.05, np.array([0.0, -6.0, 0.0])
    R = look(C, (0, 0, 0), 0.0)
    fps = 30000 / 1001
    view = {"id": "f1", "file": "camF.MTS", "placed": True, "position": C.tolist(), "R_room_to_camera": R.tolist(), "f_px": f, "k1": k1,
            "t0_event": 0.0, "t1_event": 9.0, "width": w, "height": h}
    json.dump({"units": "metres", "recordings": [{"id": "F", "files": ["camF.MTS"], "width": w, "height": h, "views": [view]}]}, open(d + "/cameras.json", "w"))
    vid = {"codec_type": "video", "width": w, "height": h, "avg_frame_rate": "30000/1001"}
    json.dump({"reference": "none", "cameras": [{"file": "camF.MTS", "duration": 9.0, "start": 0.0, "video": vid, "video_start": 0.0, "audio_start": 0.0,
                                                 "picture": {"measured": True, "offset": 0.1}, "sync": {"ok": True, "offset": 0.0, "rate": 1.0}}]}, open(d + "/event.json", "w"))
    im = np.full((h, w, 3), 110, np.uint8)
    dots = {"green": (200, 100), "blue": (500, 250)}
    for name, (u, v) in dots.items():
        im[v - 6:v + 6, u - 6:u + 6] = (0, 255, 0) if name == "green" else (0, 0, 255)
    Image.fromarray(im).save(d + "/flat.png")
    inv = np.full((h // 2, w // 2), 1 / 8.0, np.float32)
    inv[:, :w // 4] = 1 / 4.0
    np.save(d + "/inv.npy", inv)
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "k3d_relief.py"), "--picture", d + "/flat.png", "--inverse-depth", d + "/inv.npy", "--cameras", d + "/cameras.json",
                        "--view", "f1", "--name", "f", "-o", d + "/f.npz"], capture_output=True, text=True)
    if not check(r.returncode == 0 and os.path.isfile(d + "/f.npz"), "k3d_relief.py: picture laid on its depth %s" % r.stderr[-300:]):
        return
    # the layer: crop 400x300 at (100, 40) of the recording's picture, colour on the left, matte on the right; 30 frames
    x0, y0, cw, ch, n = 100, 40, 400, 300, 30
    film = np.zeros((n, ch, 2 * cw, 3), np.uint8)
    film[:, :, :cw] = 30
    for i in range(n):
        u = 60 + 4 * i
        film[i, 100:124, u:u + 24] = (255, 0, 0)
        film[i, 92:132, cw + u - 8:cw + u + 32] = 255
    enc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (2 * cw, ch), "-r", "30000/1001", "-i", "-", "-c:v", "libx264",
                          "-crf", "8", "-pix_fmt", "yuv420p", d + "/layer.mp4"], input=film.tobytes(), capture_output=True)
    json.dump({"tool": "evpeople layer", "packed": "layer.mp4", "size": [cw, ch], "source": "/x/camF.MTS", "source_size": [w, h], "crop": [x0, y0, cw, ch],
               "fps": "30000/1001", "frames": n, "t0": 2.0}, open(d + "/layer.json", "w"))
    json.dump({"rows": [[t / 2, 0.0, -3.0, 0.4, 0.01] for t in range(12)]}, open(d + "/place.json", "w"))
    Cg = np.array([1.2, -6.2, 0.3])
    Rg = look(Cg, (0.2, 0, 0.1), 0.0)
    fg = 320 / math.tan(math.radians(30))
    json.dump({"name": "side", "size": [w, h], "show": ["relief.f"], "keys": [{"t": 1.0, "position": Cg.tolist(), "look_at": [0.2, 0, 0.1], "hfov": 60},
                                                                            {"t": 3.0, "position": Cg.tolist(), "look_at": [0.2, 0, 0.1], "hfov": 60}]}, open(d + "/side.json", "w"))
    ok, dt = run_blender(blender, "k3d_scene.py", ["--event", d + "/event.json", "--cameras", d + "/cameras.json", "--t0", 0, "--relief", d + "/f.npz", "--figure", d + "/layer.json",
                                                   "--place", d + "/place.json", "--figure-gain", 0.5, "--shot", d + "/side.json", "--mix", "display", "-o", d + "/scene.blend", "--report", d + "/report.json"], log)
    if not check(enc.returncode == 0 and ok and os.path.isfile(d + "/report.json"), "scene built with a relief, a person and a camera move (%.0f s)" % dt):
        return
    rep = json.load(open(d + "/report.json"))
    fig = (rep.get("figures") or [{}])[0]
    first = round(1 + 2.1 * fps)                            # the film starts at 2.0 on the sound's clock, and the picture comes 0.1 s later
    check(fig.get("first_frame") == first and [x["name"] for x in rep.get("shots", [])] == ["shot.side"] and rep["reliefs"][0]["shown"],
          "the person's film starts at frame %s (%d, picture offset counted); the move is in the scene" % (fig.get("first_frame"), first))
    at = lambda i: (first + i - 1 + 0.25) / fps             # event time a quarter into the scene frame that shows film frame i

    def flat(u, v):                                         # the real picture's pixel, as a lens with no distortion gives it
        xd, yd = (u - w / 2) / f, (v - h / 2) / f
        x, y = xd, yd
        for _ in range(30):
            g = 1 + k1 * (x * x + y * y)
            x, y = xd / g, yd / g
        return np.array([x, y, 1.0])

    for cam, out, pose in (("F", "own", None), ("shot.side", "side", (Cg, Rg, fg, fg, w / 2, h / 2))):
        ok, dt = run_blender(blender, "k3d_render.py", ["--blend", d + "/scene.blend", "--camera", cam, "--times", at(3), at(20), at(-3), "--device", "cpu", "--samples", SAMPLES,
                                                        "-o", d + "/" + out], log)
        if not check(ok and os.path.isfile(d + "/" + out + "/000002.png"), "rendered through %s (%.0f s)" % (cam, dt)):
            continue
        worst = {}
        for j, i in enumerate((3, 20)):
            pic = load("%s/%s/%06d.png" % (d, out, j))
            ray = flat(x0 + 60 + 4 * i + 12, y0 + 112)
            want = {"red": ray * 3.0, "green": np.array([(dots["green"][0] - w / 2) / f, (dots["green"][1] - h / 2) / f, 1]) * 4.0,
                    "blue": np.array([(dots["blue"][0] - w / 2) / f, (dots["blue"][1] - h / 2) / f, 1]) * 8.0}
            for name, p in want.items():
                uv = project(R.T @ p + C, *(pose or (C, R, f, f, w / 2, h / 2)))[0]
                got, _ = centroid(name, pic, "display")
                worst[name] = max(worst.get(name, 0), float(np.linalg.norm(got - uv)) if got is not None else 99)
        check(max(worst.values()) < 1.0, "%s: person on the right film frame and place, and things near and far in the relief: off by %s px"
              % (cam, ", ".join("%s %.2f" % x for x in worst.items())))
        red = load("%s/%s/000001.png" % (d, out))[..., 0].max()
        check(abs(red - 0.5 ** (1 / 2.2)) < 0.04, "%s: --figure-gain 0.5 gives half the light (red %.3f, should be %.3f)" % (cam, red, 0.5 ** (1 / 2.2)))
        gone = weight_for("red", load("%s/%s/000002.png" % (d, out)), "display").sum()
        check(gone < 2.0, "%s: nobody there before the film starts (red left: %.2f)" % (cam, gone))
    # k3d_over.py: the same move, the room by evsplat.py and the person by Blender. Room: a green ball in view, a blue one right behind the person
    py = next((p for p in (os.environ.get("K3D_PYTHON"), "/opt/k3d/venv/bin/python", sys.executable) if p and os.path.isfile(p)
               and subprocess.run([p, "-c", "import numba"], capture_output=True).returncode == 0), None)
    if py is None:
        print("SKIP  k3d_over.py (no Python with numba)")
    else:
        red, stand = R.T @ (flat(x0 + 60 + 12 + 12, y0 + 112) * 3.0) + C, np.array([0.0, -3.0, 0])
        u, v = (C - stand)[:2], (Cg - stand)[:2]             # this time the flat figure is turned to face the new camera
        red = stand + rot_axis([0, 0, 1], math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u @ v))) @ (red - stand)
        json.dump(dict(json.load(open(d + "/side.json")), turn_figures=1.0), open(d + "/side_turn.json", "w"))
        ball = np.array([[2.2, 0.0, 0.9], Cg + 2.0 * (red - Cg)])
        write_3dgs_ply(d + "/two.ply", ball, np.array([[0, 1.0, 0], [0, 0, 1.0]]), np.full((2, 3), 0.05), np.tile([1.0, 0, 0, 0], (2, 1)), np.full(2, 0.99))
        r = subprocess.run([sys.executable, os.path.join(TOOLS, "k3d_over.py"), "--blend", d + "/scene.blend", "--path", d + "/side_turn.json", "--room", d + "/two.ply", "--size", "%dx%d" % (w, h),
                            "--times", str(at(3)), str(at(-3)), "--samples", str(SAMPLES), "--python", py, "-o", d + "/over"], capture_output=True, text=True)
        if check(r.returncode == 0 and os.path.isfile(d + "/over/000001.png"), "k3d_over.py ran %s" % (r.stdout + r.stderr)[-300:].strip()):
            a_, b_ = load(d + "/over/000000.png"), load(d + "/over/000001.png")
            off = [float(np.linalg.norm(got - project(p, Cg, Rg, fg, fg, w / 2, h / 2)[0])) if got is not None else 99.0
                   for got, p in ((centroid("green", a_, "display")[0], ball[0]), (centroid("red", a_, "display")[0], red), (centroid("blue", b_, "display")[0], ball[1]))]
            hid = weight_for("blue", a_, "display").sum() / max(weight_for("blue", b_, "display").sum(), 1e-9)
            check(max(off) < 0.5 and hid < 0.05, "k3d_over.py: room and person, turned to the camera, land where they should (%s px) and the person covers the room behind (%.0f%% of it left)"
                  % (", ".join("%.2f" % x for x in off), 100 * hid))
    z = np.load(d + "/f.npz")
    far = z["verts"]
    check(len(z["verts"]) > 321 * 181 and abs(float(far[:, 1].max()) - 2.0) < 0.01 and abs(float(far[:, 1].min()) + 2.0) < 0.01,
          "relief: two flat surfaces 4 m and 8 m in front of the camera (y %.2f and %.2f), the gap between them filled" % (far[:, 1].min(), far[:, 1].max()))


def main():
    blender = find_blender()
    if blender is None:
        print("SKIP  Blender is not installed (looked at $K3D_BLENDER, /opt/k3d/blender/blender and the PATH)")
        return 0
    try:
        import PIL  # noqa: F401
    except ImportError:
        print("SKIP  Pillow is not installed")
        return 0
    keep = "--keep" in sys.argv
    d = tempfile.mkdtemp(prefix="k3d_blender_test_")
    log = os.path.join(d, "blender.log")
    t_all = time.time()
    try:
        make_inputs(d)
        common = ["--event", d + "/event.json", "--solve", d + "/solve", "--slides", d + "/slides.json"]

        # --- build
        ok, dt = run_blender(blender, "k3d_scene.py", common + ["--room", d + "/room.ply", "-o", d + "/scene/scene.blend",
                                                               "--report", d + "/scene/report.json"], log)
        if not check(ok and os.path.isfile(d + "/scene/scene.blend"), "scene built from made-up inputs (%.0f s)" % dt):
            return 1
        rep = json.load(open(d + "/scene/report.json"))
        print("      Blender %s, room as %s (%s)" % (rep["blender"], rep.get("room_kind"), rep.get("room_count")))
        check(abs(rep["fps"] - 30000 / 1001) < 1e-9 and abs(rep["t0"]) < 1e-9, "clock: %.4f frames a second, starts at t=%.3f" % (rep["fps"], rep["t0"]))
        check(len(rep["cameras"]) == 2 and rep["cameras"][1]["keyed"] == ["direction", "lens"] and rep["cameras"][0]["keyed"] == [],
              "two cameras; the second has its direction and lens keyed: %s" % [c["keyed"] for c in rep["cameras"]])
        check(rep["markers"] == 5, "timeline markers: %d (2 recordings, 3 slide changes)" % rep["markers"])
        check(len(rep["sound"]) == 1 and rep["sound"][0]["frame"] == 1, "sound strip of the reference recording at frame 1")
        check(rep.get("slides", {}).get("pictures") == 2, "two slide pictures on the display")
        check(rep.get("sparse_points") == 300, "the solve's 300 sparse points are in the scene (COLMAP text model)")
        check(rep.get("warnings") == [], "no warnings: %s" % rep.get("warnings"))

        # --- camera A: fixed, rolled, lens centre off the middle. Two times: one per slide.
        ok, dt = run_blender(blender, "k3d_render.py", ["--blend", d + "/scene/scene.blend", "--camera", "A", "--times", 3.0, 7.0,
                                                        "--device", "cpu", "--samples", SAMPLES, "-o", d + "/A"], log)
        if check(ok and os.path.isfile(d + "/A/000001.png"), "rendered camera A without a display (%.0f s)" % dt):
            poseA = cam_pose(CAM_A, 3.0)
            for i, (t, k) in enumerate(((3.0, 1), (7.0, 2))):
                im = load(d + "/A/%06d.png" % i)
                check(im.shape[:2] == (CAM_A["h"], CAM_A["w"]), "camera A picture is %dx%d" % (im.shape[1], im.shape[0]))
                check_markers(im, poseA, "camera A, t=%.0f" % t)
                mid, _ = project(DISPLAY.mean(0), *poseA)
                g = pixel(im, mid)
                check(np.abs(g - SLIDE_GREY[k]).max() < 0.03, "camera A, t=%.0f: display shows slide %d (grey %.2f, wanted %.2f)" % (t, k, g.mean(), SLIDE_GREY[k]))
                spot = DISPLAY[0] + SPOT_UV[0] * (DISPLAY[1] - DISPLAY[0]) + SPOT_UV[1] * (DISPLAY[3] - DISPLAY[0])
                uv, _ = project(spot, *poseA)
                got, _ = centroid("magenta", im)
                err = float(np.linalg.norm(got - uv)) if got is not None else 99
                check(err < 0.5, "camera A, t=%.0f: the slide is the right way round (its mark is off by %.3f px)" % (t, err))
            # colours: the middle of a wall square must come out as it went in
            im = load(d + "/A/000000.png")
            worst = 0.0
            for (a, b) in ((0.5, 1.5), (1.5, 0.5), (4.5, 1.5)):        # on the display wall (face 3): x, z
                uv, _ = project((a, SIZE[1], b), *poseA)
                want = float(wall_grey(3, np.array(a), np.array(b)))
                worst = max(worst, float(np.abs(pixel(im, uv, 3) - want).max()))
            check(worst < 0.04, "splat colours come out as they went in (worst difference %.3f of 1)" % worst)
            sh = json.load(open(d + "/A/shot.json"))
            Cs, qs = np.array(sh["frames"][0]["position"]), np.array(sh["frames"][0]["q"])
            q0 = quat_of(poseA[1] @ R0)
            check(np.abs(Cs - to_solve(poseA[0])).max() < 1e-5 and min(np.abs(qs - q0).max(), np.abs(qs + q0).max()) < 1e-5
                  and abs(sh["frames"][0]["cx"] - CAM_A["cx"]) < 1e-3 and abs(sh["frames"][0]["fx"] - 700) < 1e-3,
                  "camera A read back from Blender equals the solve (position, rotation, lens)")

        # --- camera B: pans and zooms, pixels not square. At two of its solved times and between two others.
        tb = [2.0, 4.0, 5.3]
        ok, dt = run_blender(blender, "k3d_render.py", ["--blend", d + "/scene/scene.blend", "--camera", "cam.B", "--times"] + tb
                             + ["--device", "cpu", "--samples", SAMPLES, "-o", d + "/B"], log)
        if check(ok and os.path.isfile(d + "/B/%06d.png" % (len(tb) - 1)), "rendered camera B (%.0f s)" % dt):
            for i, t in enumerate(tb):
                im = load(d + "/B/%06d.png" % i)
                check_markers(im, cam_pose(CAM_B, t), "camera B, t=%.1f%s" % (t, "" if i < 2 else " (between solved poses)"))

        # --- a new camera path, given in scene space (metres, z up) and in solve space
        shot = {"name": "new", "size": [800, 450], "space": "scene", "keys": [
            {"t": 2.0, "position": [0.8, 2.0, 1.0], "look_at": [3.0, 4.5, 1.2], "hfov": 60},
            {"t": 4.0, "position": [2.0, 1.0, 2.5], "look_at": [3.0, 4.5, 1.2], "roll": 10, "focal_mm": 40}]}
        json.dump(shot, open(d + "/shot_scene.json", "w"))
        C2 = np.array([2.0, 1.0, 2.5])
        R2 = look(C2, (3.0, 4.5, 1.2), 10.0)
        shot2 = {"name": "new2", "size": [800, 450], "keys": [
            {"t": 4.0, "position": to_solve(C2).tolist(), "direction": (R0.T @ R2[2]).tolist(), "roll": 10, "fx": 40 * 800 / 36.0}]}
        json.dump(shot2, open(d + "/shot_solve.json", "w"))
        f1 = 400 / math.tan(math.radians(30))
        f2 = 40 * 800 / 36.0
        for name, path, times, poses in (
                ("scene space", "shot_scene.json", [2.0, 4.0],
                 [(np.array([0.8, 2.0, 1.0]), look((0.8, 2.0, 1.0), (3.0, 4.5, 1.2), 0.0), f1, f1, 400, 225), (C2, R2, f2, f2, 400, 225)]),
                ("solve space", "shot_solve.json", [4.0], [(C2, R2, f2, f2, 400, 225)])):
            out = d + "/" + path[:-5]
            ok, dt = run_blender(blender, "k3d_render.py", ["--blend", d + "/scene/scene.blend", "--path", d + "/" + path, "--times"] + times
                                 + ["--device", "cpu", "--samples", SAMPLES, "-o", out], log)
            if check(ok and os.path.isfile(out + "/%06d.png" % (len(times) - 1)), "rendered a new camera path given in %s (%.0f s)" % (name, dt)):
                for i, t in enumerate(times):
                    check_markers(load(out + "/%06d.png" % i), poses[i], "new path (%s), t=%.0f" % (name, t))

        # --- a video of the path
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            ok, dt = run_blender(blender, "k3d_render.py", ["--blend", d + "/scene/scene.blend", "--path", d + "/shot_scene.json", "--t", 2.0, 2.3,
                                                            "--size", "320x180", "--device", "cpu", "--samples", 8, "--sound", "-o", d + "/shot.mp4"], log)
            n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames,width,height",
                                "-of", "csv=p=0", d + "/shot.mp4"], capture_output=True, text=True).stdout.strip()
            au = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", d + "/shot.mp4"],
                                capture_output=True, text=True).stdout.strip()
            check(ok and n == "320,180,9" and au == "aac", "video of a path with the scene's sound: %s, sound %s (want 320,180,9 and aac; %.0f s)" % (n, au or "none", dt))
            # k3d_compare.py --event: a made-up recording of camera A (its picture with slide 1, then with slide 2 from
            # event time 5 on, first frame at file time 0.5 as the event file says). Camera B has no recording: skipped.
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "10", "-t", "3.5", "-i", d + "/A/000000.png",
                                "-loop", "1", "-framerate", "10", "-t", "3", "-i", d + "/A/000001.png", "-filter_complex",
                                "[0][1]concat=n=2:v=1:a=0,format=yuv420p", "-c:v", "libx264", "-crf", "10", "-output_ts_offset", "0.5",
                                "-f", "mp4", d + "/camA.MTS"], capture_output=True, text=True)
            r2 = subprocess.run([sys.executable, os.path.join(TOOLS, "k3d_compare.py"), "--blend", d + "/scene/scene.blend", "--event", d + "/event.json",
                                 "--t", "6.0", "--width", "480", "--samples", str(SAMPLES), "-o", d + "/compare_event"],
                                capture_output=True, text=True, env={**os.environ, "K3D_BLENDER": blender})
            open(log, "a").write(r.stderr + r2.stdout + r2.stderr)
            cj = json.load(open(d + "/compare_event/compare.json"))["cameras"] if os.path.isfile(d + "/compare_event/compare.json") else [{}, {}]
            a_, b_ = (cj + [{}, {}])[:2]
            check(r.returncode == 0 and r2.returncode == 0 and (a_.get("psnr_db") or 0) > 30 and abs(a_.get("file_time", 0) - 4.98 / 1.00001) < 1e-6
                  and "skipped" in b_, "k3d_compare.py --event: the recording's frame of t=6 agrees with Blender's picture (PSNR %.1f dB); "
                  "the camera without a recording is skipped" % (a_.get("psnr_db") or 0))
        else:
            print("SKIP  video output and comparison with a recording (no ffmpeg)")

        if shutil.which("ffmpeg"):
            os.makedirs(d + "/people")
            picture_depth_and_person(blender, d + "/people", log)
        else:
            print("SKIP  a person cut out of a recording (no ffmpeg)")

        # --- removing an object: a box around the blue ball
        box = d + "/add_box.py"
        open(box, "w").write(
            "import bpy\nbpy.ops.wm.open_mainfile(filepath=%r)\n"
            "bpy.ops.mesh.primitive_cube_add(size=0.5, location=%r)\nbpy.context.object.name = 'remove.ball'\n"
            "bpy.ops.wm.save_as_mainfile(filepath=%r)\n" % (d + "/scene/scene.blend", MARKERS["blue"][0], d + "/scene/scene_box.blend"))
        r = subprocess.run([blender, "-b", "--factory-startup", "-P", box], capture_output=True, text=True)
        #     (rendered with --mix display: half-clear splats mixed as splat trainers mix them; solid things must not change)
        ok, dt = run_blender(blender, "k3d_render.py", ["--blend", d + "/scene/scene_box.blend", "--camera", "A", "--times", 3.0, "--mix", "display",
                                                        "--device", "cpu", "--samples", SAMPLES, "-o", d + "/A_box"], log)
        if check(r.returncode == 0 and ok and os.path.isfile(d + "/A_box/000000.png"), "rendered with a removal box around the blue ball (%.0f s)" % dt):
            im = load(d + "/A_box/000000.png")
            _, tot = centroid("blue", im, "display")
            check(tot < 2.0, "the blue ball is gone (blue left: %.2f)" % tot)
            poseA = cam_pose(CAM_A, 3.0)
            check_markers(im, poseA, "camera A with the box", skip=("blue",), mix="display")
            worst = float(np.abs(pixel(im, project(DISPLAY.mean(0), *poseA)[0]) - SLIDE_GREY[1]).max())
            for (a, b) in ((0.5, 1.5), (1.5, 0.5), (4.5, 1.5)):
                worst = max(worst, float(np.abs(pixel(im, project((a, SIZE[1], b), *poseA)[0], 3) - float(wall_grey(3, np.array(a), np.array(b)))).max()))
            check(worst < 0.04, "--mix display: the slide and the solid walls keep their colours (worst difference %.3f of 1)" % worst)

        # --- how half-clear splats are mixed: a white splat of opacity 0.5 over grey, over black, and plain grey
        sub = d + "/mix"
        os.makedirs(sub)
        write_3dgs_ply(sub + "/room.ply", np.array([[0, 2, 0], [3, 2, 0], [-3, 2, 0], [-3, 2.5, 0]], float),
                       np.array([[1, 1, 1], [.5, .5, .5], [1, 1, 1], [.5, .5, .5]], float), np.tile([0.6, 0.002, 0.6], (4, 1)),
                       np.tile([1.0, 0, 0, 0], (4, 1)), np.array([0.5, 0.999, 0.5, 0.999]))
        json.dump({"world": {"matrix": np.eye(4).tolist()}, "cameras": [
            {"name": "M", "width": 640, "height": 200, "position": [0, -6, 0], "poses": [
                {"t": 0.0, "q": quat_of(look((0, -6, 0), (0, 2, 0), 0.0)).tolist(), "fx": 640 * 30 / 36.0}]}]}, open(sub + "/cameras.json", "w"))
        ok, dt = run_blender(blender, "k3d_scene.py", ["--cameras", sub + "/cameras.json", "--room", sub + "/room.ply", "-o", sub + "/scene.blend"], log)
        got = {}
        for mix in ("linear",):                 # (a render with --mix display of a scene built without it: the removal-box render above)
            ok2, dt2 = run_blender(blender, "k3d_render.py", ["--blend", sub + "/scene.blend", "--camera", "M", "--times", 0.0, "--mix", mix,
                                                              "--device", "cpu", "--samples", 64, "-o", sub + "/" + mix + ".png"], log) if ok else (False, 0)
            dt += dt2
            if ok2 and os.path.isfile(sub + "/" + mix + ".png"):
                im = load(sub + "/" + mix + ".png")
                got[mix] = [float(pixel(im, (u, 100), 2).mean()) for u in (120, 320, 520)]     # over grey, over black, plain grey
        if check(len(got) == 1, "rendered the mixing scene Blender's own way (%.0f s)" % dt):
            check(np.abs(np.array(got["linear"]) - [0.80, 0.735, 0.50]).max() < 0.03,
                  "Blender's own mixing is in linear light: %.3f %.3f %.3f (0.80 0.735 0.50)" % tuple(got["linear"]))
        # the same scene BUILT with --mix display: every render of it mixes that way, and the room comes back out with its real colours
        ok, dt = run_blender(blender, "k3d_scene.py", ["--cameras", sub + "/cameras.json", "--room", sub + "/room.ply", "--mix", "display", "--trainer-blur", "0.3@960",
                                                       "--report", sub + "/report_d.json", "-o", sub + "/scene_d.blend"], log)
        ok2, dt2 = run_blender(blender, "k3d_render.py", ["--blend", sub + "/scene_d.blend", "--camera", "M", "--times", 0.0,
                                                          "--device", "cpu", "--samples", 64, "-o", sub + "/built.png"], log) if ok else (False, 0)
        ok3, dt3 = run_blender(blender, "k3d_export.py", ["--blend", sub + "/scene_d.blend", "--room", sub + "/room_out.ply"], log) if ok2 else (False, 0)
        if check(ok and ok2 and ok3 and os.path.isfile(sub + "/built.png") and os.path.isfile(sub + "/room_out.ply"),
                 "scene built with --mix display: rendered and the room exported (%.0f s)" % (dt + dt2 + dt3)):
            im = load(sub + "/built.png")
            v = [float(pixel(im, (u, 100), 2).mean()) for u in (120, 320, 520)]
            a_, b_ = read_ply(sub + "/room.ply"), read_ply(sub + "/room_out.ply")
            worst = max(float(np.abs(a_[k] - b_[k]).max()) for k in ("f_dc_0", "f_dc_1", "f_dc_2", "opacity", "x", "scale_0", "scale_1", "scale_2"))
            tb = json.load(open(sub + "/report_d.json")).get("trainer_blur") or {}
            want = math.sqrt(0.3) * 8.0 / (640 * 30 / 36.0 * 960 / 640)        # the splats stand 8 m (one 8.5) from the camera
            check(abs(tb.get("median_width", 0) / want - 1) < 0.02, "--trainer-blur widens each splat by the trainer's blur at its distance: %.5f (%.5f)" % (tb.get("median_width", 0), want))
            check(np.abs(np.array(v) - [0.75, 0.50, 0.50]).max() < 0.03 and len(a_) == len(b_) and worst < 1e-3,
                  "built that way it renders %.3f %.3f %.3f (0.75 0.50 0.50), and the exported room has its real colours and sizes (worst difference %.1e)"
                  % (v[0], v[1], v[2], worst))

        # --- taking decisions back out: a camera's path, the room without the removed ball, a listing
        ok, dt = run_blender(blender, "k3d_export.py", ["--blend", d + "/scene/scene_box.blend", "--camera", "B", "--path", d + "/B_path.json",
                                                        "--t", 2.0, 6.0, "--step", 1.0, "--room", d + "/room_out.ply", "--list", "--report", d + "/list.json"], log)
        if check(ok and os.path.isfile(d + "/B_path.json") and os.path.isfile(d + "/room_out.ply"), "exported a camera path and the room (%.0f s)" % dt):
            sh = json.load(open(d + "/B_path.json"))
            worst = 0.0
            for k in sh["keys"]:
                C, Rt, fx, fy, cx, cy = cam_pose(CAM_B, k["t"])
                q0, q = quat_of(Rt @ R0), np.array(k["q"])
                worst = max(worst, min(np.abs(q - q0).max(), np.abs(q + q0).max()), np.abs(np.array(k["position"]) - to_solve(C)).max(),
                            abs(k["fx"] - fx) / fx, abs(k["fy"] - fy) / fy, abs(k["cx"] - cx) / 100, abs(k["cy"] - cy) / 100)
            check(len(sh["keys"]) == 5 and worst < 1e-4 and sh["size"] == [640, 480], "exported path of camera B equals its solve at 5 times (worst difference %.1e)" % worst)
            src, dst = read_ply(d + "/room.ply"), read_ply(d + "/room_out.ply")
            gone = len(src) - len(dst)
            kept = np.ones(len(src), bool)
            kept[len(src) - len(MARKERS) + list(MARKERS).index("blue")] = False
            same = gone == 1 and src.dtype.names == dst.dtype.names and \
                all(np.abs(src[k][kept] - dst[k]).max() < 2e-5 for k in src.dtype.names if not k.startswith(("rot_", "n")))
            qa = np.stack([src["rot_%d" % i][kept] for i in range(4)], 1) if gone == 1 else np.zeros((1, 4))
            qb = np.stack([dst["rot_%d" % i] for i in range(4)], 1) if gone == 1 else np.ones((1, 4))
            same = same and np.minimum(np.abs(qa - qb).max(1), np.abs(qa + qb).max(1)).max() < 2e-5
            check(same, "exported room equals the input splats (with their extra 'support' number), minus the one removed ball (%d gone)" % gone)
            flags = np.fromfile(d + "/room_out.ply.keep.u8", np.uint8) if os.path.isfile(d + "/room_out.ply.keep.u8") else np.zeros(0)
            check(len(flags) == len(src) and np.array_equal(flags.astype(bool), kept), "the list of kept splats matches (one byte per splat)")
            ls = json.load(open(d + "/list.json"))
            check([c["name"] for c in ls["cameras"]] == ["cam.A", "cam.B"] and ls["removal_boxes"] == ["remove.ball"] and ls["room"]["kind"] == "splats",
                  "listing names the cameras, the removal box and the room")

        # --- the other editing box: keep only what is inside (here: the red ball)
        open(box, "w").write(
            "import bpy\nbpy.ops.wm.open_mainfile(filepath=%r)\n"
            "bpy.ops.mesh.primitive_cube_add(size=0.5, location=%r)\nbpy.context.object.name = 'keep.this'\n"
            "bpy.ops.wm.save_as_mainfile(filepath=%r)\n" % (d + "/scene/scene.blend", MARKERS["red"][0], d + "/scene/scene_keep.blend"))
        r = subprocess.run([blender, "-b", "--factory-startup", "-P", box], capture_output=True, text=True)
        ok, dt = run_blender(blender, "k3d_export.py", ["--blend", d + "/scene/scene_keep.blend", "--room", d + "/room_keep.ply"], log)
        if check(r.returncode == 0 and ok and os.path.isfile(d + "/room_keep.ply"), "exported the room with a keep box around the red ball (%.0f s)" % dt):
            only = read_ply(d + "/room_keep.ply")
            want = to_solve(MARKERS["red"][0])
            check(len(only) == 1 and abs(only["x"][0] - want[0]) + abs(only["y"][0] - want[1]) + abs(only["z"][0] - want[2]) < 1e-5,
                  "only the red ball is left (%d splat)" % len(only))

        # --- a solve that is only a COLMAP model (binary, in sparse/0): cameras, poses in name order, sparse points as the room
        sub = d + "/colmap_only"
        json.dump({"A_000.00.jpg": 3.0, "B_002.00.jpg": {"t": 2.0, "camera": "close", "file": "/somewhere/camB.MTS"},   # times alone, or with a camera name
                   "B_004.00": {"t": 4.0, "camera": "close", "file": "/somewhere/camB.MTS"}, "B_006.00.png": {"t": 6.0, "camera": "close"}},
                  open(d + "/frame_times.json", "w"))
        ok, dt = run_blender(blender, "k3d_scene.py", ["--solve", d + "/solve_bin", "--room", d + "/room.ply", "--slides", d + "/slides.json",
                                                       "--frame-times", d + "/frame_times.json", "-o", sub + "/scene.blend", "--report", sub + "/report.json"], log)
        ok2, dt2 = run_blender(blender, "k3d_render.py", ["--blend", sub + "/scene.blend", "--camera", "close", "--times", 4.0,
                                                          "--device", "cpu", "--samples", SAMPLES, "-o", sub + "/B"], log) if ok else (False, 0)
        if check(ok and ok2 and os.path.isfile(sub + "/B/000000.png"), "solve given as a COLMAP binary model only: built and rendered (%.0f s)" % (dt + dt2)):
            rep2 = json.load(open(sub + "/report.json"))
            check(rep2.get("sparse_points") == 300 and [(c["name"], c["poses"], c["files"]) for c in rep2["cameras"]] == [("cam.cam1", 1, []), ("cam.close", 3, ["camB.MTS"])],
                  "COLMAP model read: 300 sparse points; cameras with 1 and 3 poses, the second named and tied to its recording by the times file")
            C, Rt, _, _, cx, cy = cam_pose(CAM_B, 4.0)                   # second image of camera 2, placed at t=4 by the times file
            f0 = CAM_B["keys"][0][3]                                     # a COLMAP camera has one lens for all its images
            check_markers(load(sub + "/B/000000.png"), (C, Rt, f0, f0 * CAM_B["aspect"], cx, cy), "COLMAP-only camera 2, second pose")

        # --- the display placed from where two cameras saw its corners (one view half size, first pixel centre at 0,0)
        views = []
        for cam, t, size, centre in ((CAM_A, 3.0, None, 0.5), (CAM_B, 4.0, [320, 240], 0.0)):
            pose = cam_pose(cam, t)
            k = size[0] / cam["w"] if size else 1.0
            views.append({"camera": cam["name"], "t": t, "first_pixel_centre": centre,
                          "corners": [(project(X, *pose)[0] * k - (0.5 - centre)).tolist() for X in DISPLAY]})
            if size:
                views[-1]["size"] = size
        json.dump({"display": {"views": views}, "slides": [{"t": 1.0, "image": "deck/Page-01.png"}]}, open(d + "/slides_views.json", "w"))
        sub = d + "/display_views"
        ok, dt = run_blender(blender, "k3d_scene.py", ["--solve", d + "/solve", "--slides", d + "/slides_views.json", "-o", sub + "/scene.blend",
                                                       "--report", sub + "/report.json"], log)
        if check(ok and os.path.isfile(sub + "/report.json"), "scene built with the display given as corners seen by two cameras (%.0f s)" % dt):
            dr = json.load(open(sub + "/report.json")).get("display") or {}
            got = np.array(dr.get("corners", np.zeros((4, 3)))) @ (S * R0).T + T0
            err = float(np.abs(got - DISPLAY).max())
            check(err < 1e-4 and dr.get("worst_px", 9) < 0.01, "display corners found in 3D from two views: off by %.1e m, %.1e px" % (err, dr.get("worst_px", 9)))

        # --- the slide tool's own event file; a camera that holds still between moves (t_end); a lens with distortion
        cjh = json.load(open(d + "/solve/cameras.json"))
        for c in cjh["cameras"]:
            if c["name"] == "A":
                c["k1"] = -0.08
                c["poses"][0].update({"image": "A_real.png", "t": 3.0})      # the picture it was solved from shows slide 1
            else:
                for p in c["poses"]:
                    p["t_end"] = p["t"] + 0.6

        def seen(cam, t, k1=0.0):               # the display's corners in a camera's real picture, first pixel centre at 0,0
            C, Rt, fx, fy, cx, cy = cam_pose(cam, t)
            out = []
            for X in DISPLAY:
                p = Rt @ (np.asarray(X, float) - C)
                x, y = p[0] / p[2], p[1] / p[2]
                g = 1 + k1 * (x * x + y * y)
                out.append([fx * x * g + cx - 0.5, fy * y * g + cy - 0.5])
            return out

        json.dump(cjh, open(d + "/cameras_hold.json", "w"))
        tool = {"version": 1, "tool": "evslides", "time": "event", "deck": {"folder": d + "/deck"},
                "timeline": [{"page": 1, "image": "Page-01.png", "start": 1.0, "end": 5.0, "image_path": d + "/deck/Page-01.png"},
                             {"page": 2, "image": "Page-02.png", "start": 5.0, "end": 9.0}],
                "recordings": [
                    {"name": "a", "files": [d + "/camA.MTS"], "size": [960, 540],
                     "corner_stretches": [{"start": 2.0, "end": 8.0, "quad": seen(CAM_A, 3.0, -0.08), "samples": 10, "how": "f"}]},
                    {"name": "b", "files": [d + "/camB.MTS"], "size": [640, 480],
                     "corner_stretches": [{"start": 3.0, "end": 3.5, "quad": [[5, 5], [50, 5], [50, 30], [5, 30]], "samples": 50, "how": "f"},  # camera moving then: not to be used
                                          {"start": 4.1, "end": 4.5, "quad": seen(CAM_B, 4.0), "samples": 5, "how": "s"}]}]}
        json.dump(tool, open(d + "/slides_tool.json", "w"))
        sub = d + "/slides_tool"
        ok, dt = run_blender(blender, "k3d_scene.py", ["--event", d + "/event.json", "--solve", d + "/solve", "--cameras", d + "/cameras_hold.json", "--room", d + "/room.ply",
                                                       "--slides", d + "/slides_tool.json", "-o", sub + "/scene.blend", "--report", sub + "/report.json"], log)
        ok2, dt2 = run_blender(blender, "k3d_export.py", ["--blend", sub + "/scene.blend", "--camera", "B", "--path", sub + "/B_hold.json",
                                                          "--t", 4.3, 4.3], log) if ok else (False, 0)
        if check(ok and ok2 and os.path.isfile(sub + "/B_hold.json"), "scene built from the slide tool's own file, with a camera that holds still (%.0f s)" % (dt + dt2)):
            rp = json.load(open(sub + "/report.json"))
            dr, sr = rp.get("display") or {}, rp.get("slides") or {}
            got = np.array(dr.get("corners", np.zeros((4, 3)))) @ (S * R0).T + T0
            err = float(np.abs(got - DISPLAY).max())
            check(err < 1e-4 and dr.get("worst_px", 9) < 0.01 and sr.get("pictures") == 2 and sr.get("changes") == 3,
                  "display placed through a distorting lens, only from moments when the camera stands still: off by %.1e m; %s pictures, %s changes (want 2, 3)"
                  % (err, sr.get("pictures"), sr.get("changes")))
            k = json.load(open(sub + "/B_hold.json"))["keys"][0]
            C, Rt, fx, fy, cx, cy = cam_pose(CAM_B, 4.0)
            check(np.abs(np.array(k["position"]) - to_solve(C)).max() < 1e-5 and abs(k["fx"] - fx) / fx < 1e-5,
                  "camera B at t=4.3 stands as at t=4.0 (lens %.1f px, solved %.1f)" % (k["fx"], fx))
            # k3d_compare.py takes the lens distortion out of the real frame: camera A's picture as a lens with k1 = -0.08 gives it
            if os.path.isfile(d + "/A/000000.png"):
                from PIL import Image
                C, Rt, fx, fy, cx, cy = cam_pose(CAM_A, 3.0)
                im = load(d + "/A/000000.png")
                h, w = im.shape[:2]
                u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
                xd, yd = (u - cx) / fx, (v - cy) / fy
                x, y = xd.copy(), yd.copy()
                for _ in range(30):                             # where the perfect picture holds what this pixel shows
                    g = 1 - 0.08 * (x * x + y * y)
                    x, y = xd / g, yd / g
                su, sv = np.clip(fx * x + cx - 0.5, 0, w - 1.001), np.clip(fy * y + cy - 0.5, 0, h - 1.001)
                x0, y0 = su.astype(int), sv.astype(int)
                a_, b_ = (su - x0)[..., None], (sv - y0)[..., None]
                real = im[y0, x0] * (1 - a_) * (1 - b_) + im[y0, x0 + 1] * a_ * (1 - b_) + im[y0 + 1, x0] * (1 - a_) * b_ + im[y0 + 1, x0 + 1] * a_ * b_
                os.makedirs(d + "/real_pictures")
                Image.fromarray((real * 255 + 0.5).astype(np.uint8)).save(d + "/real_pictures/A_real.png")
                raw = 10 * math.log10(1.0 / ((real - im) ** 2).mean())
                r = subprocess.run([sys.executable, os.path.join(TOOLS, "k3d_compare.py"), "--blend", sub + "/scene.blend", "--images", d + "/real_pictures",
                                    "--only", "A", "--width", str(w), "--samples", str(SAMPLES), "--overlay", "-o", d + "/compare_real"],
                                   capture_output=True, text=True, env={**os.environ, "K3D_BLENDER": blender})
                open(log, "a").write(r.stdout + r.stderr)
                cj = json.load(open(d + "/compare_real/compare.json"))["cameras"] if os.path.isfile(d + "/compare_real/compare.json") else [{}]
                got = cj[0].get("psnr_db") or 0
                check(r.returncode == 0 and got > 30 and got > raw + 5 and abs((cj[0].get("distortion_removed") or {}).get("k1", 0) + 0.08) < 1e-9,
                      "k3d_compare.py takes the lens distortion out of the real frame: PSNR %.1f dB (%.1f dB with the distortion left in)" % (got, raw))

        # --- the camera solve tool's own cameras.json: recordings with views, in the room's own frame; a view is a stretch
        #     in which the camera stood still. Times given on the event clock, or in the recording's file (camB: t = rate * file + offset)
        def view(cam, t, vid, **more):
            C, Rt, fx, _, _, _ = cam_pose(cam, t)
            return {"id": vid, "file": d + "/cam%s.MTS" % cam["name"], "placed": True, "position": list(C),
                    "R_room_to_camera": Rt.tolist(), "f_px": fx, "k1": 0.01, **more}

        def in_file_b(t):
            return (t + 98.0) / 0.99999

        vj = {"units": "metres", "recordings": [
            {"id": "wide", "files": [d + "/camA.MTS"], "tripod": True, "width": 960, "height": 540,
             "views": [view(CAM_A, 3.0, "a1", t0_event=2.0, t1_event=8.0), {"id": "a2", "placed": False}]},
            {"id": "close", "files": ["camB.MTS"], "tripod": True, "width": 640, "height": 480,
             "views": [view(CAM_B, 4.0, "b2", t0=in_file_b(4.0), t1=in_file_b(4.6)), view(CAM_B, 2.0, "b1", t0=in_file_b(2.0), t1=in_file_b(2.6))]},
            {"id": "hand", "files": ["camC.MTS"], "tripod": False, "width": 640, "height": 480,     # one frame, taken 0.4 s after the moment looked at
             "views": [view(CAM_B, 6.0, "h1", single_frame=True, t0=30.0, t1=30.0, frame_time=30.4, t0_event=5.0, t1_event=5.0)]}]}
        json.dump(vj, open(d + "/cameras_views.json", "w"))
        sub = d + "/views"
        ok, dt = run_blender(blender, "k3d_scene.py", ["--event", d + "/event.json", "--cameras", d + "/cameras_views.json", "-o", sub + "/scene.blend",
                                                       "--report", sub + "/report.json"], log)
        ok2, dt2 = run_blender(blender, "k3d_export.py", ["--blend", sub + "/scene.blend", "--camera", "close", "--path", sub + "/close.json",
                                                          "--t", 3.3, 4.3, "--step", 1.0], log) if ok else (False, 0)
        if check(ok and ok2 and os.path.isfile(sub + "/close.json"), "scene built from the camera solve tool's own cameras.json (%.0f s)" % (dt + dt2)):
            rv = json.load(open(sub + "/report.json"))
            k33, k43 = json.load(open(sub + "/close.json"))["keys"][:2]
            C, Rt, fx, _, _, _ = cam_pose(CAM_B, 4.0)
            check([(c["name"], c["poses"], c["files"]) for c in rv["cameras"]] == [("cam.wide", 2, ["camA.MTS"]), ("cam.close", 4, ["camB.MTS"]), ("cam.hand", 1, ["camC.MTS"])]
                  and abs(rv["cameras"][2]["t_first"] - 5.4) < 1e-6 and np.abs(np.array(k43["position"]) - C).max() < 1e-5 and np.abs(rot_of(k43["q"]) - Rt).max() < 1e-5
                  and abs(k43["fx"] - 640) < 1e-3 and abs(k43["cx"] - 320) < 1e-3 and abs(k33["fx"] - 580) < 0.01,
                  "views become held poses on the event clock, in the room's frame as it is: lens %.1f px inside a hold (640), %.1f between holds (580)"
                  % (k43["fx"], k33["fx"]))

        # --- the room in other forms (the .glb is the .obj turned into glTF by Blender, still in the solve's own axes)
        conv = d + "/to_glb.py"
        open(conv, "w").write("import bpy\nbpy.ops.wm.read_factory_settings(use_empty=True)\n"
                              "bpy.ops.wm.obj_import(filepath=%r, forward_axis='Y', up_axis='Z')\n"
                              "bpy.ops.export_scene.gltf(filepath=%r, export_format='GLB', export_yup=False)\n" % (d + "/cubes.obj", d + "/cubes.glb"))
        r = subprocess.run([blender, "-b", "--factory-startup", "-P", conv], capture_output=True, text=True)
        open(log, "a").write(r.stdout + r.stderr)
        for label, room, extra in (("room from .spz", "room.spz", []),
                                   ("room as a mesh with vertex colours (.ply)", "cubes.ply", []), ("room as a mesh in glTF (.glb)", "cubes.glb", [])):
            sub = d + "/" + room.replace(".", "_") + ("_pts" if extra else "")
            ok, dt = run_blender(blender, "k3d_scene.py", common + ["--room", d + "/" + room, "-o", sub + "/scene.blend"] + extra, log)
            ok2, dt2 = run_blender(blender, "k3d_render.py", ["--blend", sub + "/scene.blend", "--camera", "A", "--times", 3.0,
                                                               "--device", "cpu", "--samples", SAMPLES, "-o", sub + "/A"], log) if ok else (False, 0)
            if check(ok and ok2 and os.path.isfile(sub + "/A/000000.png"), "%s: built and rendered (%.0f s)" % (label, dt + dt2)):
                check_markers(load(sub + "/A/000000.png"), cam_pose(CAM_A, 3.0), label)
    finally:
        print("time: %.0f s" % (time.time() - t_all))
        if keep or FAILED:
            print("files kept in", d)
        else:
            shutil.rmtree(d, ignore_errors=True)
    if FAILED:
        print("\n%d check(s) FAILED" % len(FAILED))
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
