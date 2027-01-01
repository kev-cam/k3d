# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared by k3d_scene.py, k3d_render.py and k3d_export.py. Runs inside Blender's own Python.

Conventions used everywhere in this folder
------------------------------------------
Solve space   the coordinates of the camera solve. Cameras, room and display are all given in it.
Scene space   Blender's world: Z up, metres when the solve says how big a metre is.
              Everything sits under one empty object, "k3d_world", which holds solve -> scene.
Camera pose   as COLMAP writes it: X_cam = R * X_world + t, camera looks along +z, x right, y down.
              Quaternions are (w, x, y, z).
Pixels        (0, 0) is the top-left corner of the top-left pixel, so the first pixel's centre is
              (0.5, 0.5).  u = fx * x/z + cx,  v = fy * y/z + cy.
Event time    seconds on the event's reference clock (evsync's t_ref).
              frame = 1 + (t - t0) * fps, and fractions of a frame are used when rendering.
"""
import json, math, os, struct, sys
import numpy as np

try:
    import bpy
    from mathutils import Matrix, Quaternion, Vector
except ImportError:                      # lets the pure functions be imported outside Blender
    bpy = None

VERSION = 1
WORLD = "k3d_world"
SENSOR = 36.0                            # mm; every camera uses a 36 mm wide sensor, fitted by width


def die(msg):
    print("k3d: ERROR: " + msg, flush=True)
    sys.exit(1)


def script_args():
    """Arguments after '--' on Blender's command line."""
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


# ----------------------------------------------------------------------------- rotations

def qvec_to_rotmat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rotmat_to_qvec(R):
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1 + R[i, i] - R[j, j] - R[k, k], 1e-12)) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


FLIP = np.diag([1.0, -1.0, -1.0])        # solve camera axes (x right, y down, z forward) <-> Blender's (x right, y up, z back)


def pose_to_blender(R_wc, position):
    """Solve pose -> (location, 3x3 rotation of the Blender camera object), both in solve space."""
    return np.asarray(position, float), np.asarray(R_wc, float).T @ FLIP


def pose_from_blender(M):
    """3x3 or 4x4 matrix of a Blender camera (in solve space) -> R_wc (scale removed)."""
    R = np.asarray(M, float)[:3, :3]
    R = R / np.linalg.norm(R, axis=0, keepdims=True)
    return (R @ FLIP).T


def look_rotation(direction, up, roll_deg=0.0):
    """R_wc of a camera looking along `direction` with `up` as the upward hint, rolled clockwise."""
    z = np.asarray(direction, float)
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, [1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    a = math.radians(roll_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return Rz @ R


def pose_at(times, rotations, values, t):
    """A camera's rotation and other figures at time t, by the rule Blender follows between keys:
    the rotation quaternion and every other figure go linearly from one solved pose to the next.
    rotations: n x 3 x 3 (world to camera). values: n x k. -> (R, values_at_t)"""
    times = np.asarray(times, float)
    values = np.asarray(values, float).reshape(len(times), -1)
    if t <= times[0] or len(times) == 1:
        return np.asarray(rotations[0], float), values[0]
    if t >= times[-1]:
        return np.asarray(rotations[-1], float), values[-1]
    i = int(np.searchsorted(times, t, side="right")) - 1
    a = (t - times[i]) / (times[i + 1] - times[i])
    q0, q1 = rotmat_to_qvec(rotations[i]), rotmat_to_qvec(rotations[i + 1])
    if q0 @ q1 < 0:
        q1 = -q1
    return qvec_to_rotmat((1 - a) * q0 + a * q1), (1 - a) * values[i] + a * values[i + 1]


def project(X, C, R, fx, fy, cx, cy):
    p = np.asarray(R, float) @ (np.asarray(X, float) - np.asarray(C, float))
    return np.array([fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy])


def undistort(u, v, fx, fy, cx, cy, dist):
    """Where a pixel of the real (distorted) picture would be in a picture with no lens distortion.
    dist: {'k1', 'k2', 'k3', 'p1', 'p2'} as COLMAP and OpenCV use them; missing terms are zero."""
    k1, k2, k3 = (float(dist.get(k) or 0.0) for k in ("k1", "k2", "k3"))
    p1, p2 = (float(dist.get(k) or 0.0) for k in ("p1", "p2"))
    xd, yd = (u - cx) / fx, (v - cy) / fy
    x, y = xd, yd
    for _ in range(50):                                  # fixed-point steps: settles fast for real lenses
        r2 = x * x + y * y
        rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / rad, (yd - dy) / rad
    return fx * x + cx, fy * y + cy


def triangulate(views):
    """The point closest to all the viewing rays. views: [(C, R, fx, fy, cx, cy, u, v), ...] from at
    least two different positions. -> (X, [distance in pixels between each view's u, v and X seen again])"""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for C, R, fx, fy, cx, cy, u, v in views:
        d = np.asarray(R, float).T @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        d /= np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ np.asarray(C, float)
    if np.linalg.cond(A) > 1e8:
        die("cannot place a point in 3D: all views of it are from one position")
    X = np.linalg.solve(A, b)
    return X, [float(np.linalg.norm(project(X, C, R, fx, fy, cx, cy) - (u, v))) for C, R, fx, fy, cx, cy, u, v in views]


# ----------------------------------------------------------------------------- COLMAP model

COLMAP_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
                 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
                 8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


def find_colmap(folder):
    """Folder that holds cameras/images/points3D (.txt or .bin), looking in the usual places."""
    for sub in ("", "sparse/0", "sparse", "export/sparse/0", "export", "colmap/sparse/0", "colmap", "model"):
        d = os.path.join(folder, sub)
        for ext in (".bin", ".txt"):
            if os.path.isfile(os.path.join(d, "images" + ext)) and os.path.isfile(os.path.join(d, "cameras" + ext)):
                return d, ext
    return None, None


def read_colmap(folder):
    """-> {'cameras': {id: {model, width, height, params}}, 'images': {id: {q, t, camera_id, name}},
           'xyz': Nx3, 'rgb': Nx3 (0..255)}  or None when the folder has no model."""
    d, ext = find_colmap(folder)
    if d is None:
        return None
    cams, imgs = {}, {}
    xyz, rgb = [], []
    if ext == ".txt":
        for line in open(os.path.join(d, "cameras.txt")):
            p = line.split()
            if not p or p[0].startswith("#"):
                continue
            cams[int(p[0])] = {"model": p[1], "width": int(p[2]), "height": int(p[3]), "params": [float(v) for v in p[4:]]}
        lines = [l for l in open(os.path.join(d, "images.txt")) if not l.startswith("#")]
        i = 0
        while i < len(lines):
            p = lines[i].split()
            if len(p) >= 10:
                imgs[int(p[0])] = {"q": [float(v) for v in p[1:5]], "t": [float(v) for v in p[5:8]],
                                   "camera_id": int(p[8]), "name": " ".join(p[9:])}
                i += 2                        # the next line lists the 2D points
            else:
                i += 1
        pf = os.path.join(d, "points3D.txt")
        if os.path.isfile(pf):
            for line in open(pf):
                p = line.split()
                if len(p) >= 7 and not p[0].startswith("#"):
                    xyz.append([float(v) for v in p[1:4]])
                    rgb.append([int(v) for v in p[4:7]])
    else:
        with open(os.path.join(d, "cameras.bin"), "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
                name, npar = COLMAP_MODELS[model]
                cams[cid] = {"model": name, "width": w, "height": h, "params": list(struct.unpack("<%dd" % npar, f.read(8 * npar)))}
        with open(os.path.join(d, "images.bin"), "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                iid = struct.unpack("<i", f.read(4))[0]
                v = struct.unpack("<7d", f.read(56))
                cid = struct.unpack("<i", f.read(4))[0]
                name = b""
                while True:
                    c = f.read(1)
                    if c in (b"\0", b""):
                        break
                    name += c
                n2 = struct.unpack("<Q", f.read(8))[0]
                f.seek(24 * n2, 1)
                imgs[iid] = {"q": list(v[:4]), "t": list(v[4:]), "camera_id": cid, "name": name.decode()}
        pf = os.path.join(d, "points3D.bin")
        if os.path.isfile(pf):
            with open(pf, "rb") as f:
                for _ in range(struct.unpack("<Q", f.read(8))[0]):
                    rec = struct.unpack("<Q3d3BdQ", f.read(8 + 24 + 3 + 8 + 8))
                    xyz.append(rec[1:4])
                    rgb.append(rec[4:7])
                    f.seek(8 * rec[8], 1)
    return {"cameras": cams, "images": imgs, "folder": d,
            "xyz": np.array(xyz, float).reshape(-1, 3), "rgb": np.array(rgb, float).reshape(-1, 3)}


def colmap_intrinsics(cam):
    """-> fx, fy, cx, cy, {distortion terms}"""
    m, p = cam["model"], cam["params"]
    if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "FOV"):
        if m == "FOV":
            return p[0], p[1], p[2], p[3], {"omega": p[4]}
        dist = {("k%d" % (i + 1)): v for i, v in enumerate(p[3:])}
        return p[0], p[0], p[1], p[2], dist
    names = ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"]
    return p[0], p[1], p[2], p[3], {names[i]: v for i, v in enumerate(p[4:])}


# ----------------------------------------------------------------------------- PLY

PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
             "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
             "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def ply_header(path):
    """-> {'format', 'elements': [(name, count, [(type, name)])], 'data_start'}"""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            die("%s is not a PLY file" % path)
        fmt, elements = None, []
        while True:
            line = f.readline()
            if not line:
                die("%s: PLY header has no end" % path)
            p = line.decode("ascii", "replace").split()
            if not p:
                continue
            if p[0] == "format":
                fmt = p[1]
            elif p[0] == "element":
                elements.append((p[1], int(p[2]), []))
            elif p[0] == "property":
                elements[-1][2].append((" ".join(p[1:-1]), p[-1]))
            elif p[0] == "end_header":
                break
        return {"format": fmt, "elements": elements, "data_start": f.tell()}


def ply_kind(path):
    """'splats', 'mesh' or 'points', from the header alone."""
    h = ply_header(path)
    el = {name: (count, props) for name, count, props in h["elements"]}
    names = {n for _, n in el.get("vertex", (0, []))[1]}
    if {"scale_0", "rot_0", "opacity", "f_dc_0"} <= names:
        return "splats"
    if el.get("face", (0, []))[0] > 0:
        return "mesh"
    return "points"


def read_ply_vertices(path):
    """The vertex element as a numpy structured array (binary little endian or ascii)."""
    h = ply_header(path)
    name, count, props = h["elements"][0]
    if name != "vertex":
        die("%s: the first PLY element is not 'vertex'" % path)
    if any(t.startswith("list") for t, _ in props):
        die("%s: list properties on vertices are not supported" % path)
    if h["format"] == "binary_little_endian":
        dt = np.dtype([(n, "<" + PLY_TYPES[t]) for t, n in props])
        with open(path, "rb") as f:
            f.seek(h["data_start"])
            return np.fromfile(f, dt, count)
    if h["format"] == "ascii":
        with open(path, "rb") as f:
            f.seek(h["data_start"])
            raw = np.loadtxt(f, max_rows=count, ndmin=2)
        out = np.zeros(count, np.dtype([(n, PLY_TYPES[t]) for t, n in props]))
        for i, (_, n) in enumerate(props):
            out[n] = raw[:, i]
        return out
    die("%s: PLY format %s is not supported" % (path, h["format"]))


SH_C0 = 0.28209479177387814


def write_splat_ply(path, pos, f_dc, alpha, scale, quat, sh_rest=None, extra=None):
    """Standard 3DGS .ply. f_dc: Nx3 raw colour terms; alpha 0..1; scale in length units; quat w,x,y,z;
    sh_rest: N x K x 3 (coefficient, channel) or None; extra: {name: N floats} written after the rest."""
    n = len(pos)
    k = 0 if sh_rest is None else sh_rest.shape[1]
    extra = extra or {}
    names = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + ["f_rest_%d" % i for i in range(3 * k)]
             + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"] + list(extra))
    arr = np.zeros(n, dtype=[(nm, "<f4") for nm in names])
    for nm, v in extra.items():
        arr[nm] = v
    arr["x"], arr["y"], arr["z"] = np.asarray(pos, float).T
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = np.asarray(f_dc, float).T
    for i in range(3 * k):                               # the file stores channel by channel
        arr["f_rest_%d" % i] = sh_rest[:, i % k, i // k]
    a = np.clip(np.asarray(alpha, float), 1e-6, 1 - 1e-6)
    arr["opacity"] = np.log(a / (1 - a))
    ls = np.log(np.maximum(np.asarray(scale, float), 1e-12))
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = ls.T
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = np.asarray(quat, float).T
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n).encode())
        for nm in names:
            f.write(("property float %s\n" % nm).encode())
        f.write(b"end_header\n")
        f.write(arr.tobytes())


# ----------------------------------------------------------------------------- scene time

def scene_fps(scene):
    """Frames per second; the exact figure kept by k3d_scene.py when there is one."""
    return float(scene.get("k3d_fps") or scene.render.fps / scene.render.fps_base)


def frame_of(scene, t):
    """Event time in seconds -> frame number (not rounded)."""
    return 1.0 + (t - scene["k3d_t0"]) * scene_fps(scene)


def time_of(scene, frame):
    return scene["k3d_t0"] + (frame - 1.0) / scene_fps(scene)


def go_to_time(scene, t):
    f = frame_of(scene, t)
    whole = math.floor(f + 1e-6)
    sub = f - whole
    scene.frame_set(int(whole), subframe=float(min(max(sub, 0.0), 0.999999)))


# ----------------------------------------------------------------------------- Blender helpers

def world_object(scene=None):
    return bpy.data.objects.get(WORLD)


def world_matrix():
    w = world_object()
    return np.array(w.matrix_world) if w else np.eye(4)


def collection(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def fcurves_of(id_block):
    ad = id_block.animation_data
    act = ad.action
    if hasattr(act, "fcurves"):                       # Blender before 5.0
        return act.fcurves
    from bpy_extras import anim_utils
    return anim_utils.action_get_channelbag_for_slot(act, ad.action_slot).fcurves


def set_keys(struct_, prop, frames, values, interp="LINEAR"):
    """Keyframe struct_.prop (number or vector) at `frames`, replacing any earlier keys."""
    frames = np.asarray(frames, float)
    values = np.asarray(values, float).reshape(len(frames), -1)
    struct_.keyframe_insert(prop, frame=float(frames[0]))
    path = struct_.path_from_id(prop)
    fcs = fcurves_of(struct_.id_data)
    for i in range(values.shape[1]):
        fc = fcs.find(path, index=i)
        kp = fc.keyframe_points
        kp.clear()
        kp.add(len(frames))
        co = np.empty(2 * len(frames))
        co[0::2] = frames
        co[1::2] = values[:, i]
        kp.foreach_set("co", co)
        for p in kp:
            p.interpolation = interp
        fc.update()


def make_camera(name, width, height, coll, parent):
    cam = bpy.data.cameras.new(name)
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = SENSOR
    ob = bpy.data.objects.new(name, cam)
    ob.rotation_mode = "QUATERNION"
    ob.parent = parent
    coll.objects.link(ob)
    ob["k3d_width"], ob["k3d_height"] = int(width), int(height)
    ob["k3d_aspect"] = 1.0
    return ob


def key_camera(scene, ob, times, positions, rotations, fx, fy, cx, cy):
    """Give a camera its solved motion. times: event seconds (n). positions: n x 3 (solve space).
    rotations: n x 3 x 3 world-to-camera. fx, fy, cx, cy: n each, in pixels of the camera's own size."""
    n = len(times)
    w, h = ob["k3d_width"], ob["k3d_height"]
    frames = [frame_of(scene, t) for t in times]
    locs = np.asarray(positions, float).reshape(n, 3)
    quats = np.zeros((n, 4))
    prev = None
    for i in range(n):
        _, M = pose_to_blender(rotations[i], locs[i])
        q = Matrix(M.tolist()).to_quaternion()
        if prev is not None and q.dot(prev) < 0:
            q.negate()
        prev = q.copy()
        quats[i] = q[:]
    lens = np.asarray(fx, float) * SENSOR / w
    aspect = float((np.asarray(fx, float) / np.asarray(fy, float)).mean())   # one pixel shape per camera
    ob["k3d_aspect"] = aspect
    # Blender counts both shifts in picture widths, and the vertical one before the pixel shape is applied
    shx = (w / 2.0 - np.asarray(cx, float)) / w
    shy = (np.asarray(cy, float) - h / 2.0) / w * aspect
    cam = ob.data
    ob.location, ob.rotation_quaternion = locs[0].tolist(), quats[0].tolist()
    cam.lens, cam.shift_x, cam.shift_y = float(lens[0]), float(shx[0]), float(shy[0])

    def varies(a, tol):
        return n > 1 and float(np.abs(a - a[0]).max()) > tol

    keyed = []
    if varies(locs, 1e-9):
        set_keys(ob, "location", frames, locs); keyed.append("position")
    if varies(quats, 1e-9):
        set_keys(ob, "rotation_quaternion", frames, quats); keyed.append("direction")
    if varies(lens, 1e-7):
        set_keys(cam, "lens", frames, lens); keyed.append("lens")
    if varies(shx, 1e-9):
        set_keys(cam, "shift_x", frames, shx); keyed.append("shift_x")
    if varies(shy, 1e-9):
        set_keys(cam, "shift_y", frames, shy); keyed.append("shift_y")
    return keyed


def use_camera(scene, ob, size=None):
    """Make `ob` the render camera, with its own picture size (or `size`) and pixel shape."""
    scene.camera = ob
    w, h = int(ob.get("k3d_width", scene.render.resolution_x)), int(ob.get("k3d_height", scene.render.resolution_y))
    if size:
        w, h = int(size[0]), int(size[1])
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    a = float(ob.get("k3d_aspect", 1.0))               # fx / fy
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = (1.0, a) if a >= 1 else (1.0 / a, 1.0)


def camera_state(scene, ob):
    """The camera as it stands at the current frame, in solve space:
    {'position', 'q' (world-to-camera, w x y z), 'fx', 'fy', 'cx', 'cy', 'width', 'height'}"""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    M = np.linalg.inv(world_matrix()) @ np.array(ev.matrix_world)
    w = int(ob.get("k3d_width", scene.render.resolution_x))
    h = int(ob.get("k3d_height", scene.render.resolution_y))
    cam = ev.data
    if cam.sensor_fit == "VERTICAL" or (cam.sensor_fit == "AUTO" and h > w):
        fit, sensor = h, (cam.sensor_height if cam.sensor_fit == "VERTICAL" else cam.sensor_width)
    else:
        fit, sensor = w, cam.sensor_width
    fx = cam.lens * fit / sensor
    aspect = float(ob.get("k3d_aspect", 1.0))
    st = {"position": M[:3, 3].tolist(), "q": rotmat_to_qvec(pose_from_blender(M)).tolist(),
          "fx": fx, "fy": fx / aspect,
          "cx": w / 2.0 - cam.shift_x * fit, "cy": h / 2.0 + cam.shift_y * fit / aspect, "width": w, "height": h}
    # a real camera also carries its lens distortion (not in Blender's picture): terms as solved, k1 over time
    dist = json.loads(ob["k3d_distortion"]) if isinstance(ob.get("k3d_distortion"), str) else {}
    if isinstance(ob.get("k3d_k1"), str):
        tk, k1 = json.loads(ob["k3d_k1"])
        dist["k1"] = float(np.interp(time_of(scene, scene.frame_current + scene.frame_subframe), tk, k1))
    if any(dist.values()):
        st["distortion"] = {k: v for k, v in dist.items() if v}
    return st


# ----------------------------------------------------------------------------- splat point clouds

def attr_get(pc, name, width):
    a = pc.attributes[name]
    buf = np.zeros(len(a.data) * width, np.float32)
    a.data.foreach_get("color" if a.data_type == "FLOAT_COLOR" else "vector" if width > 1 and a.data_type != "QUATERNION" else "value", buf)
    return buf.reshape(-1, width) if width > 1 else buf


def attr_set(pc, name, dtype, values):
    a = pc.attributes.get(name) or pc.attributes.new(name, dtype, "POINT")
    v = np.asarray(values, np.float32)
    key = {"FLOAT": "value", "QUATERNION": "value", "FLOAT_COLOR": "color"}.get(dtype, "vector")
    a.data.foreach_set(key, v.ravel())


def is_splats(ob):
    return ob is not None and ob.type == "POINTCLOUD" and getattr(ob.data, "type", "") == "GAUSSIAN_SPLAT"


def splats_read(pc):
    """All splat data of a Blender splat point cloud as numpy arrays."""
    d = {"position": attr_get(pc, "position", 3), "base": attr_get(pc, "radiance:base", 4),
         "scale": attr_get(pc, "scale", 3), "rotation": attr_get(pc, "rotation", 4)}
    sh = []
    i = 0
    while ("radiance:sh_%d" % i) in pc.attributes:
        sh.append(attr_get(pc, "radiance:sh_%d" % i, 3))
        i += 1
    d["sh"] = np.stack(sh, axis=1) if sh else None          # N x K x 3
    if "k3d_scale0" in pc.attributes:                       # the sizes as the file had them (see widen_splats)
        d["scale0"] = attr_get(pc, "k3d_scale0", 3)
    # any other plain number per splat that came in with the file (for example a support count)
    d["extra"] = {a.name: attr_get(pc, a.name, 1) for a in pc.attributes
                  if a.domain == "POINT" and a.data_type == "FLOAT" and a.name != "radius"}
    return d


def splats_write(pc, d):
    """Replace the contents of a splat point cloud (the number of splats may change)."""
    n = len(d["position"])
    if len(pc.points) != n:
        pc.resize(n)
    attr_set(pc, "position", "FLOAT_VECTOR", d["position"])
    attr_set(pc, "radiance:base", "FLOAT4", d["base"])
    attr_set(pc, "scale", "FLOAT_VECTOR", d["scale"])
    attr_set(pc, "rotation", "QUATERNION", d["rotation"])
    if d.get("sh") is not None:
        for i in range(d["sh"].shape[1]):
            attr_set(pc, "radiance:sh_%d" % i, "FLOAT_VECTOR", d["sh"][:, i])
    if d.get("scale0") is not None:
        attr_set(pc, "k3d_scale0", "FLOAT_VECTOR", d["scale0"])
    for name, v in (d.get("extra") or {}).items():
        attr_set(pc, name, "FLOAT", v)
    pc.update_tag()


def widen_splats(d, positions, poses, blur, train_width):
    """Make up for the screen blur of splat trainers. -> (changed splat data, figures)

    A trainer's renderer widens every splat on the screen by a fixed blur (0.3 px^2 is usual) and the
    trained room counts on it: most of its splats are thinner than that blur. Blender draws the
    splats as they are, and a trained room then looks full of holes and too dark. Here every splat
    is widened in 3D by the blur's width at the splat, as the real cameras saw it: the median over
    the poses that had it in the picture of  sqrt(blur) * depth / focal length,  with the focal
    length in pixels of a picture train_width wide. The sizes from the file are kept as "scale0".
    positions: N x 3 in the cameras' space; poses: [(C, R, fx, width, height)]."""
    X = np.asarray(positions, np.float32)
    n = len(X)
    step = max(1, len(poses) // (48 if n <= 600000 else 16))
    use = poses[::step]
    ratio = np.full((n, len(use)), np.nan, np.float32)
    anyr = np.full(n, np.inf, np.float32)
    for j, (C, R, fx, w, h) in enumerate(use):
        p = (X - np.asarray(C, np.float32)) @ np.asarray(R, np.float32).T
        z = p[:, 2]
        f = fx * float(train_width) / float(w)
        with np.errstate(divide="ignore", invalid="ignore"):
            inside = (z > 1e-6) & (np.abs(p[:, 0] / z) < 0.55 * w / fx) & (np.abs(p[:, 1] / z) < 0.55 * h / fx)
        ratio[inside, j] = z[inside] / f
        anyr = np.minimum(anyr, np.where(z > 1e-6, z / f, np.inf))
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = np.nanmedian(ratio, axis=1)
    unseen = ~np.isfinite(r)
    r[unseen] = anyr[unseen]                                 # in no picture: as from the nearest pose that has it in front
    r[~np.isfinite(r)] = float(np.nanmedian(r[np.isfinite(r)])) if np.isfinite(r).any() else 0.0
    s = np.sqrt(blur) * r
    old = d.get("scale0") if d.get("scale0") is not None else d["scale"]
    old = np.asarray(old, np.float64)
    out = dict(d, scale=np.sqrt(old ** 2 + s[:, None].astype(np.float64) ** 2).astype(np.float32), scale0=old.astype(np.float32))
    fig = {"blur_px2": blur, "train_width": train_width, "poses_used": len(use), "median_width": float(np.median(s)),
           "splats_in_no_picture": int(unseen.sum()), "share_thinner_than_the_blur": float((old.min(1) < s).mean())}
    return out, fig


def linear_to_srgb(v):
    v = np.asarray(v, float)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 1e-12), 1 / 2.4) - 0.055)


def splats_for_display_mixing(d):
    """Splat colours changed so that Blender mixes half-clear splats the way splat trainers do.

    Blender turns a splat's colour into linear light and mixes there; a trainer mixes the display
    values themselves. Each colour is replaced here by the one that Blender's step to linear light
    turns back into the display value. With the view transform "Raw" the picture then holds display
    values, mixed as the trainer mixes them. Exact for a splat's plain colour. The part of the colour
    that changes with the viewing direction is scaled to first order only."""
    base = d["base"].astype(np.float64)
    v0 = 0.5 + SH_C0 * base[:, :3]
    base[:, :3] = (linear_to_srgb(v0) - 0.5) / SH_C0
    out = dict(d, base=base.astype(np.float32))
    if d.get("sh") is not None and d["sh"].shape[1]:
        g = np.where(v0 <= 0.0031308, 12.92, 1.055 / 2.4 * np.power(np.maximum(v0, 0.0031308), 1 / 2.4 - 1))
        out["sh"] = (d["sh"] * g[:, None, :]).astype(np.float32)
    return out


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, np.power((np.maximum(c, 0.04045) + 0.055) / 1.055, 2.4))


def splats_from_display_mixing(d):
    """The way back from splats_for_display_mixing: the colours as the splat file had them."""
    base = d["base"].astype(np.float64)
    v0 = srgb_to_linear(0.5 + SH_C0 * base[:, :3])
    base[:, :3] = (v0 - 0.5) / SH_C0
    out = dict(d, base=base.astype(np.float32))
    if d.get("sh") is not None and d["sh"].shape[1]:
        g = np.where(v0 <= 0.0031308, 12.92, 1.055 / 2.4 * np.power(np.maximum(v0, 0.0031308), 1 / 2.4 - 1))
        out["sh"] = (d["sh"] / g[:, None, :]).astype(np.float32)
    return out


def display_mixing(scene):
    """Set the loaded scene up so that its pictures mix half-clear splats in display values, as splat
    trainers do (see splats_for_display_mixing). Splat objects, picture textures and the plain point
    clouds made by k3d_scene.py are converted; anything else that shows in a render is named in the
    returned report, because it will come out too dark. Does nothing to a scene that is already set
    up this way. The .blend on disk changes only if the caller saves it."""
    rep = {"splats": 0, "pictures": 0, "points": 0, "not_converted": []}
    if scene.get("k3d_mix") == "display":
        rep["already"] = True
        return rep
    scene["k3d_mix"] = "display"
    done = set()
    for ob in bpy.data.objects:
        if ob.type in ("CAMERA", "EMPTY", "SPEAKER") or ob.data is None:
            continue
        if ob.data.name in done and ob.type == "POINTCLOUD":
            continue
        if is_splats(ob):
            splats_write(ob.data, splats_for_display_mixing(splats_read(ob.data)))
            done.add(ob.data.name)
            rep["splats"] += len(ob.data.points)
        elif ob.type == "POINTCLOUD" and "color" in ob.data.attributes:
            c = attr_get(ob.data, "color", 4)
            c[:, :3] = np.power(np.clip(c[:, :3], 0, None), 1 / 2.2)          # k3d_scene.py stored display value ^ 2.2
            attr_set(ob.data, "color", "FLOAT_COLOR", c)
            done.add(ob.data.name)
            rep["points"] += len(ob.data.points)
        else:
            ok = bool(getattr(ob.data, "materials", None)) and len(ob.data.materials) > 0
            for m in (getattr(ob.data, "materials", None) or []):
                nodes = m.node_tree.nodes if m is not None and m.node_tree else []
                em = [n for n in nodes if n.type == "EMISSION"]
                pics = [n for n in nodes if n.type == "TEX_IMAGE" and n.image is not None and not n.name.startswith("Matte")]
                if not em or not pics or not all(e.inputs["Color"].is_linked for e in em):
                    ok = False
                    continue
                for e in em:                                                   # a strength is a factor in linear light: here its display value
                    e.inputs["Strength"].default_value = max(e.inputs["Strength"].default_value, 0.0) ** (1 / 2.2)
                for n in pics:                                                 # the picture's own values go straight to the render
                    if n.image.colorspace_settings.name != "Non-Color":
                        n.image.colorspace_settings.name = "Non-Color"
                        rep["pictures"] += 1
            if not ok and not ob.hide_render and ob.name not in rep["not_converted"]:
                rep["not_converted"].append(ob.name)
    vs = scene.view_settings
    vs.view_transform = "Raw"
    try:
        vs.look = "None"
    except Exception:
        pass
    vs.exposure, vs.gamma = 0.0, 1.0
    return rep


def edit_boxes():
    """The owner's editing boxes: objects named 'remove...' and 'keep...' (mesh or empty)."""
    obs = [o for o in bpy.data.objects if o.type in ("MESH", "EMPTY")]
    return ([o for o in obs if o.name.lower().startswith("remove")],
            [o for o in obs if o.name.lower().startswith("keep")])


def removal_mask(positions_solve):
    """True for every point to leave out: inside a 'remove*' box, or, when there are 'keep*' boxes,
    outside all of them. Positions are in solve space; a box counts by its own bounding box,
    wherever the owner put it and however it was turned and scaled."""
    pts = np.asarray(positions_solve, float)
    W = world_matrix()

    def inside(ob):
        inv = np.linalg.inv(np.array(ob.matrix_world)) @ W        # solve -> the box's own space
        loc = pts @ inv[:3, :3].T + inv[:3, 3]
        if ob.type == "MESH":
            bb = np.array([list(c) for c in ob.bound_box])
            lo, hi = bb.min(0), bb.max(0)
        else:
            s = ob.empty_display_size
            lo, hi = np.full(3, -s), np.full(3, s)
        return np.all((loc >= lo) & (loc <= hi), axis=1)

    removers, keepers = edit_boxes()
    gone = np.zeros(len(pts), bool)
    for ob in removers:
        gone |= inside(ob)
    if keepers:
        kept = np.zeros(len(pts), bool)
        for ob in keepers:
            kept |= inside(ob)
        gone |= ~kept
    return gone


# ----------------------------------------------------------------------------- render engine

def setup_engine(scene, engine="cycles", device="cpu", samples=None, threads=8, denoise=False):
    """Pick the render engine. Returns a short description of what will really be used.
    Cycles touches the GPU only when device is 'gpu' ('cuda') or 'auto'."""
    engine = engine.lower()
    scene.render.threads_mode = "FIXED"
    scene.render.threads = int(threads)
    if engine in ("eevee", "blender_eevee", "blender_eevee_next"):
        ids = [e.identifier for e in type(scene.render).bl_rna.properties["engine"].enum_items]
        scene.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in ids else "BLENDER_EEVEE_NEXT"
        if samples:
            scene.eevee.taa_render_samples = int(samples)
        return "EEVEE"
    if engine in ("workbench", "blender_workbench"):
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "FLAT"
        scene.display.shading.color_type = "TEXTURE"
        return "Workbench"
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    cy.samples = int(samples or 64)
    cy.use_adaptive_sampling = False
    cy.use_denoising = bool(denoise)
    cy.max_bounces = 0                                   # the scene only emits: nothing to bounce
    cy.transparent_max_bounces = 64
    used = "Cycles, CPU, %d threads" % threads
    cy.device = "CPU"
    if device in ("auto", "cuda", "gpu"):
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "CUDA"
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == "CUDA"]
            for d in prefs.devices:
                d.use = d.type == "CUDA"
            if gpus:
                cy.device = "GPU"
                used = "Cycles, CUDA on " + gpus[0].name
            elif device != "auto":
                die("no CUDA device for Cycles")
        except Exception as e:                           # no CUDA in this build or on this machine
            if device != "auto":
                die("Cycles cannot use CUDA here: %s" % e)
    return used + ", %d samples" % cy.samples
