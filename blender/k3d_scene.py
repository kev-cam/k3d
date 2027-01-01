# SPDX-License-Identifier: GPL-3.0-or-later
"""k3d_scene - build a Blender scene of a rebuilt event.

  blender -b -P blender/k3d_scene.py -- --event EVENT.json --solve SOLVE_DIR --room ROOM
          [--cameras CAMERAS.json] [--slides SLIDES.json] [--audio FILE[@T]] ... -o SCENE.blend

What goes into the scene
  the room        Gaussian splats (.ply in the usual 3DGS layout, or .spz), a point cloud (.ply) or a
                  mesh (.ply with faces, .obj, .glb). Without --room: the solve's sparse points.
  the cameras     one Blender camera per real camera, with its solved position, and its direction and
                  lens keyed over time
  the display     a flat panel that shows the right slide at the right time
  the timeline    markers where each recording starts and where the slide changes
  the sound       in the sequencer, placed on the event's clock

Inputs (formats are described in blender/README.md)
  --event    evsync.py scan JSON: the event's clock, and when each recording starts and ends
  --solve    folder from the camera solve: a COLMAP model and cameras.json (the form in
             blender/README.md, or the one that evcam.py export writes)
  --cameras  cameras.json, when it is not SOLVE_DIR/cameras.json
  --room     the room. A folder is searched for room.ply, room.spz, point_cloud.ply
  --room-as  auto (default), splats, points, mesh
  --slides   slide timeline JSON with the corners of the display (in 3D, or as the cameras saw
             them), or the file that evslides.py event writes
  --frame-times  with a solve that is only a COLMAP model: {"image name": event seconds}
  --audio   a sound file and the event time of its first sample, FILE@SECONDS. Can be repeated.
             Without it, the event's reference recording is used.
  --relief FILE.npz   a real picture on its own depth, made by k3d_relief.py. Can be repeated. Hidden in
             renders when there is a room; a shot shows it with "show": ["relief.NAME"]
  --figure LAYER.json   a person cut out of a recording (evpeople.py layer), as a flat figure at the
             person's real place, which --place gives: {"rows": [[t, x, y, z], ...]} in solve space
             (evcam.py speaker). --figure-bright takes the layer's brightened copy; --figure-gain G makes
             the figure G times as bright (in linear light), to match a room that is brighter than its camera's picture
  --shot SHOT.json   put this camera move in the scene (collection Shots). Can be repeated
  --trainer-blur PX2[@WIDTH]   splat trainers widen every splat on the screen by a fixed blur (0.3 square
             pixels is usual) in pictures WIDTH wide (default 960); Blender does not, and shows a
             trained room with holes and too dark. This widens the splats to match. The exported
             room has its own sizes again
  --fps      frames per second, like 30000/1001 (default: the rate most of the event's video has)
  --t0 --t1  event time of the first and last frame (default: everything that was recorded)
  --up       auto (default): when the solve gives no world matrix, turn the scene so that the cameras'
             "up" is Blender's Z. none: leave solve axes as they are.
  --mix      linear (default): Blender's own mixing of half-clear splats, in linear light.
             display: the scene is set up to mix in display values, as splat trainers do, so the
             window and every render show the picture the splats were fitted to give (view
             transform "Raw", splat colours stored changed; k3d_export.py --room writes the real
             ones). Exact for splats of one plain colour each. See blender/README.md.
  --report   write a JSON summary of what was built

Runs in Blender 5.3 or later for splats; older versions fall back to points.
"""
import argparse, json, math, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
from mathutils import Matrix
import k3d_common as kc

WARN = []


def warn(msg):
    WARN.append(msg)
    print("k3d_scene: warning: " + msg, flush=True)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def parse_fps(s):
    if "/" in str(s):
        a, b = str(s).split("/")
        return float(a) / float(b) if float(b) else 0.0
    return float(s)


# ----------------------------------------------------------------------------- the event's clock

def event_files(ev):
    """Every placed recording of an evsync JSON: name, event time of start and end, video fps."""
    out = []
    for c in ev.get("cameras", []):
        sync = c.get("sync") or {}
        fit = c.get("in_recording") or sync
        if "offset" not in fit or (not sync.get("ok", True) and "in_recording" not in c):
            warn("%s is not placed on the event clock; left out" % os.path.basename(c.get("file", "?")))
            continue
        rate, off = fit.get("rate", 1.0), fit["offset"]
        start = c.get("start") or 0.0
        v = c.get("video")
        first = c.get("video_start") if v and c.get("video_start") is not None else start
        out.append({"file": c["file"], "name": os.path.basename(c["file"]), "rate": rate, "offset": off,
                    "t0": rate * first + off, "t1": rate * (start + (c.get("duration") or 0.0)) + off,
                    "audio_t0": rate * (c.get("audio_start") if c.get("audio_start") is not None else start) + off,
                    "fps": parse_fps(v.get("avg_frame_rate", 0)) if v else 0.0,
                    "picture_offset": float((c.get("picture") or {}).get("offset") or 0.0),      # picture against the file's own sound
                    "is_ref": c["file"] == ev.get("reference")})
    return out


# ----------------------------------------------------------------------------- cameras

def cameras_from_json(cj, colmap):
    """cameras.json -> [{name, width, height, files, t[], pos[], R[], fx[], fy[], cx[], cy[], dist}]"""
    out = []
    for c in cj.get("cameras", []):
        poses = c.get("poses") or [{}]
        w, h = c.get("width"), c.get("height")
        base = {k: c[k] for k in ("fx", "fy", "cx", "cy", "f", "q", "position", "tvec") if k in c}
        t, pos, R, fx, fy, cx, cy, imgs, k1 = [], [], [], [], [], [], [], [], []
        for p in poses:
            p = {**base, **p}
            if "q" not in p:
                kc.die("camera %s: a pose has no rotation 'q'" % c.get("name"))
            Ri = kc.qvec_to_rotmat(p["q"])
            if "position" in p:
                Ci = np.asarray(p["position"], float)
            elif "tvec" in p:
                Ci = -Ri.T @ np.asarray(p["tvec"], float)
            else:
                kc.die("camera %s: a pose has neither 'position' nor 'tvec'" % c.get("name"))
            f = p.get("fx", p.get("f"))
            if f is None or w is None or h is None:
                kc.die("camera %s: needs width, height and a focal length 'fx' in pixels" % c.get("name"))
            t_a = float(p.get("t", 0.0))
            t_b = float(p.get("t_end", t_a))
            for k, tk in enumerate([t_a, t_b] if t_b > t_a else [t_a]):   # with t_end the pose holds still from t to t_end
                t.append(tk); pos.append(Ci); R.append(Ri)
                fx.append(float(f)); fy.append(float(p.get("fy", f)))
                cx.append(float(p.get("cx", w / 2.0))); cy.append(float(p.get("cy", h / 2.0)))
                imgs.append(p.get("image") if k == 0 else None)
                k1.append(float(p.get("k1", c.get("k1", 0.0)) or 0.0))       # a zoom lens: its distortion can differ per pose
        order = np.argsort(t, kind="stable")
        dist = {k: c[k] for k in ("k1", "k2", "k3", "p1", "p2") if c.get(k)}
        if any(k1) and "k1" not in dist:
            dist["k1"] = float(np.median(k1))               # for the record on the camera object
        out.append({"name": str(c.get("name", "cam%d" % len(out))), "width": int(w), "height": int(h),
                    "files": [os.path.basename(f) for f in c.get("files", [])],
                    "images": [imgs[i] for i in order] if any(imgs) else None,
                    "dist": dist,
                    "t": [t[i] for i in order], "pos": [pos[i] for i in order], "R": [R[i] for i in order],
                    "fx": [fx[i] for i in order], "fy": [fy[i] for i in order],
                    "cx": [cx[i] for i in order], "cy": [cy[i] for i in order], "k1": [k1[i] for i in order]})
    return out


def cameras_from_views(cj, colmap, files):
    """The camera solve tool's own cameras.json (evcam.py export: "recordings", each with "views")
    -> the same list. One camera per recording. A view is a stretch in which the camera stood still:
    its pose is held from the stretch's first to its last moment. Times are "t0_event"/"t1_event"
    when the file has them; else the view's times in its recording file, put on the event clock with
    the event file. Picture sizes come from "width"/"height" of the view or the recording, else from
    the COLMAP model the tool wrote beside it (pictures named by view id)."""
    sizes = {}
    for im in (colmap["images"].values() if colmap else []):
        cam = colmap["cameras"][im["camera_id"]]
        sizes[os.path.splitext(os.path.basename(im["name"]))[0]] = (cam["width"], cam["height"])
    clock = {f["name"]: f for f in files}
    out, untimed, unplaced = [], 0, 0
    for r in cj.get("recordings", []):
        keys, size = [], None
        for v in r.get("views", []):
            if not v.get("placed") or "R_room_to_camera" not in v or "position" not in v:
                unplaced += 1
                continue
            name = os.path.basename(v.get("file", ""))
            one = v.get("frame_time") if v.get("single_frame") else None      # a single frame: the moment of that frame
            if "t0_event" in v:
                ta, tb = float(v["t0_event"]), float(v.get("t1_event", v["t0_event"]))
                if one is not None and v.get("t0") is not None:
                    ta = tb = ta + float(one) - float(v["t0"])
            elif name in clock and v.get("t0") is not None:
                ta, tb = (clock[name]["rate"] * float(one if one is not None else v[k]) + clock[name]["offset"] for k in ("t0", "t1"))
            else:
                untimed += 1
                continue
            wh = sizes.get(str(v.get("id"))) or ((v.get("width") or r.get("width")), (v.get("height") or r.get("height")))
            size = size or (wh if wh[0] and wh[1] else None)
            f = float(v.get("f_px") or v.get("fx") or 0.0)
            if not f:
                kc.die("camera %s: view %s has no focal length 'f_px'" % (r.get("id"), v.get("id")))
            Ri, Ci = np.asarray(v["R_room_to_camera"], float), np.asarray(v["position"], float)
            for k, tk in enumerate([ta, tb] if tb > ta else [ta]):
                keys.append((tk, Ci, Ri, f, float(v.get("k1") or 0.0), "%s.jpg" % v["id"] if k == 0 and v.get("id") else None))
        if not keys:
            continue
        if not size or not size[0] or not size[1]:
            kc.die("camera %s: picture size not known: give 'width' and 'height' in cameras.json, or keep the COLMAP "
                   "model that the solve tool exported (export/sparse/0) in the solve folder" % r.get("id"))
        keys.sort(key=lambda k: k[0])
        k1 = [k[4] for k in keys]
        w, h = int(size[0]), int(size[1])
        out.append({"name": str(r.get("id", "cam%d" % len(out))), "width": w, "height": h,
                    "files": [os.path.basename(f) for f in r.get("files", [])],
                    "images": [k[5] for k in keys] if any(k[5] for k in keys) else None,
                    "dist": {"k1": float(np.median(k1))} if any(k1) else {},
                    "t": [k[0] for k in keys], "pos": [k[1] for k in keys], "R": [k[2] for k in keys],
                    "fx": [k[3] for k in keys], "fy": [k[3] for k in keys],
                    "cx": [w / 2.0] * len(keys), "cy": [h / 2.0] * len(keys), "k1": k1})
    if untimed:
        warn("%d solved view(s) left out: no event time in cameras.json and their recording is not in the event file" % untimed)
    if unplaced:
        print("k3d_scene: %d view(s) of the solve have no pose and are left out" % unplaced, flush=True)
    return out


def cameras_from_colmap(colmap, times=None):
    """No cameras.json: the cameras come from the COLMAP model's images.
    times: {image name: event seconds}, or {image name: {"t": seconds, "camera": name, "file": recording}}.
    Images with the same "camera" name become one camera, each pose with the lens COLMAP gave its
    image. Without a name: one camera per COLMAP camera. Without times: name order, one second apart."""
    times = times or {}
    by_stem = {os.path.splitext(os.path.basename(k))[0]: v for k, v in times.items()}
    groups = {}
    for im in sorted(colmap["images"].values(), key=lambda m: m["name"]):
        base = os.path.basename(im["name"])
        stem = os.path.splitext(base)[0]                    # the list may name the picture without or with another file type
        e = next((times[k] for k in (im["name"], base, stem) if k in times), by_stem.get(stem))
        e = e if isinstance(e, dict) else {"t": e}
        key = str(e.get("camera") or "cam%d" % im["camera_id"])
        groups.setdefault(key, []).append((im, e))
    out = []
    for key, items in groups.items():
        t = [None if e.get("t") is None else float(e["t"]) for _, e in items]
        if any(v is None for v in t):
            t = [None] * len(items)
        else:
            items = [items[i] for i in np.argsort(t, kind="stable")]
            t = sorted(t)
        ims = [im for im, _ in items]
        lens = [kc.colmap_intrinsics(colmap["cameras"][m["camera_id"]]) for m in ims]
        cam = colmap["cameras"][ims[0]["camera_id"]]
        R = [kc.qvec_to_rotmat(m["q"]) for m in ims]
        pos = [-R[i].T @ np.asarray(ims[i]["t"], float) for i in range(len(ims))]
        k1 = [float(l[4].get("k1", 0.0)) for l in lens]
        dist = {k: v for k, v in lens[0][4].items() if v}
        if any(k1):
            dist["k1"] = float(np.median(k1))
        files = []
        for _, e in items:
            if e.get("file") and os.path.basename(e["file"]) not in files:
                files.append(os.path.basename(e["file"]))
        out.append({"name": key, "width": cam["width"], "height": cam["height"], "files": files,
                    "images": [m["name"] for m in ims], "dist": dist, "t": t, "pos": pos, "R": R,
                    "fx": [l[0] for l in lens], "fy": [l[1] for l in lens], "cx": [l[2] for l in lens], "cy": [l[3] for l in lens],
                    "k1": k1, "untimed": t[0] is None})
    return out


def up_from_cameras(cams):
    """Rotation (4x4) that turns the cameras' average 'up' into +Z."""
    ups = [-R[1] for c in cams for R in c["R"]]              # row 1 of R is the camera's 'down' in the world
    if not ups:
        return np.eye(4)
    u = np.mean(ups, axis=0)
    if np.linalg.norm(u) < 0.2:
        return np.eye(4)
    u = u / np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(u, z), float(u @ z)
    M = np.eye(4)
    if np.linalg.norm(v) < 1e-9:
        if c < 0:
            M[:3, :3] = np.diag([1.0, -1.0, -1.0])
        return M
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    M[:3, :3] = np.eye(3) + K + K @ K / (1 + c)
    return M


# ----------------------------------------------------------------------------- the room

def emission_material(name, attribute=None, image_node=False):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:                               # Blender before 5.0
        m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs[0])
    src = None
    if attribute:
        src = nt.nodes.new("ShaderNodeAttribute")
        src.attribute_name = attribute
        nt.links.new(src.outputs["Color"], em.inputs["Color"])
    if image_node:
        src = nt.nodes.new("ShaderNodeTexImage")
        src.name = "Slide"
        nt.links.new(src.outputs["Color"], em.inputs["Color"])
    return m, src


def make_points(name, pos, rgb, radius, coll, parent):
    """A plain point cloud: small balls with their own colour."""
    pc = bpy.data.pointclouds.new(name)
    pc.resize(len(pos))
    kc.attr_set(pc, "position", "FLOAT_VECTOR", pos)
    kc.attr_set(pc, "radius", "FLOAT", np.broadcast_to(np.asarray(radius, np.float32), (len(pos),)))
    rgba = np.concatenate([np.clip(rgb, 0, 1) ** 2.2, np.ones((len(pos), 1))], axis=1)   # to linear light
    kc.attr_set(pc, "color", "FLOAT_COLOR", rgba)
    ob = bpy.data.objects.new(name, pc)
    m, _ = emission_material(name + "_colour", attribute="color")
    pc.materials.append(m)
    ob.parent = parent
    coll.objects.link(ob)
    return ob


def import_one(op, **kw):
    before = set(bpy.data.objects)
    op(**kw)
    new = [o for o in bpy.data.objects if o not in before]
    if not new:
        kc.die("the importer made no object from %s" % kw.get("filepath"))
    return new


def adopt(obs, name, coll, parent, rot_x_deg=0.0):
    """Move freshly imported objects under the world object, keeping the file's own coordinates."""
    for i, ob in enumerate(obs):
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        coll.objects.link(ob)
        if ob.parent is None:
            ob.parent = parent
            if rot_x_deg:
                ob.matrix_basis = Matrix.Rotation(math.radians(rot_x_deg), 4, "X") @ ob.matrix_basis
        ob.name = name if i == 0 else "%s.%03d" % (name, i)
    return obs[0]


def build_room(path, kind, coll, parent, info):
    ext = os.path.splitext(path)[1].lower()
    if kind == "auto":
        kind = {".spz": "splats", ".obj": "mesh", ".glb": "mesh", ".gltf": "mesh"}.get(ext) or kc.ply_kind(path)
    info["room_file"], info["room_kind_wanted"] = path, kind
    native = "GAUSSIAN_SPLAT" in [e.identifier for e in bpy.types.PointCloud.bl_rna.properties["type"].enum_items] \
        if "type" in bpy.types.PointCloud.bl_rna.properties else False
    if kind == "splats" and native:
        if ext == ".spz":
            # .spz is y-up; Blender turns it to z-up on import. Turn it back, then flip y and z,
            # which is how a .spz made from a 3DGS .ply differs from that .ply. Net: quarter turn about x.
            ob = adopt(import_one(bpy.ops.wm.spz_import, filepath=path), "room", coll, parent, rot_x_deg=90.0)
        else:
            ob = adopt(import_one(bpy.ops.wm.ply_import, filepath=path, forward_axis="Y", up_axis="Z"), "room", coll, parent)
        if kc.is_splats(ob):
            info["room_kind"], info["room_count"] = "splats", len(ob.data.points)
            return ob
        warn("the importer did not give a splat object; falling back to points")
        bpy.data.objects.remove(ob)
    if kind in ("splats", "points"):
        if ext != ".ply":
            kc.die("%s: this Blender cannot show it as splats, and only .ply can be read as points" % path)
        v = kc.read_ply_vertices(path)
        names = v.dtype.names
        pos = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
        if "f_dc_0" in names:
            rgb = 0.5 + kc.SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
            radius = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1)).mean(1) * 1.5
            if "opacity" in names:                           # leave out splats that are nearly clear
                keep = 1 / (1 + np.exp(-v["opacity"])) > 0.3
                pos, rgb, radius = pos[keep], rgb[keep], radius[keep]
        else:
            if "red" in names:
                rgb = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(float)
                rgb = rgb / (255.0 if v["red"].dtype.kind == "u" else 1.0)
            else:
                rgb = np.full((len(pos), 3), 0.7)
            radius = point_spacing(pos) * 0.6
        ob = make_points("room", pos, rgb, radius, coll, parent)
        info["room_kind"], info["room_count"] = "points", len(pos)
        return ob
    if ext == ".obj":
        obs = import_one(bpy.ops.wm.obj_import, filepath=path, forward_axis="Y", up_axis="Z")
        ob = adopt(obs, "room", coll, parent)
    elif ext in (".glb", ".gltf"):                          # glTF is y-up and Blender turns it: turn it back
        obs = import_one(bpy.ops.import_scene.gltf, filepath=path)
        ob = adopt(obs, "room", coll, parent, rot_x_deg=-90.0)
    else:
        obs = import_one(bpy.ops.wm.ply_import, filepath=path, forward_axis="Y", up_axis="Z")
        ob = adopt(obs, "room", coll, parent)
        if ob.type == "MESH" and ob.data.color_attributes and not ob.data.materials:
            m, _ = emission_material("room_colour", attribute=ob.data.color_attributes[0].name)
            ob.data.materials.append(m)
    for o in obs:                                           # the scene has no lamps: surfaces show their own colour
        if o.type == "MESH":
            for m in o.data.materials:
                if m is not None:
                    make_shadeless(m)
    info["room_kind"] = "mesh"
    info["room_count"] = sum(len(o.data.vertices) for o in obs if o.type == "MESH")
    return ob


def make_shadeless(mat):
    """Rewire a lit material so that it simply shows its base colour."""
    nt = mat.node_tree
    if nt is None:
        return
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if out is None or not out.inputs["Surface"].is_linked:
        return
    shader = out.inputs["Surface"].links[0].from_node
    if shader.type != "BSDF_PRINCIPLED":
        return
    base = shader.inputs["Base Color"]
    em = nt.nodes.new("ShaderNodeEmission")
    if base.is_linked:
        nt.links.new(base.links[0].from_socket, em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = base.default_value
    nt.links.new(em.outputs[0], out.inputs["Surface"])


def point_spacing(pos):
    """Usual distance from a point to its nearest neighbour, for a ball size: the median over a
    sample, so a few stray points far away do not count."""
    n = len(pos)
    if n < 2:
        return 0.01
    rng = np.random.default_rng(0)
    ref = np.asarray(pos, np.float32)[rng.choice(n, min(n, 20000), replace=False)]
    m = min(len(ref), 1000)
    best = np.empty(m, np.float32)
    for i in range(0, m, 250):
        a = ref[i:i + 250]
        d2 = ((a[:, None, :] - ref[None, :, :]) ** 2).sum(2)
        d2[np.arange(len(a)), np.arange(i, i + len(a))] = np.inf      # not the point itself
        best[i:i + 250] = np.sqrt(d2.min(1))
    best = best[best > 0]
    if not len(best):
        return 0.01
    return float(np.median(best)) * math.sqrt(len(ref) / n)           # the sample is thinner than the cloud (points on surfaces)


def sparse_radius(xyz, cams):
    """Ball size per sparse point: a quarter of the usual gap between points, but never more than
    1/500 of the distance to the nearest solved camera position, so that a point close to a
    camera does not fill its picture."""
    radius = np.full(len(xyz), point_spacing(xyz) * 0.25)
    C = np.array([p for c in cams for p in c["pos"]], float).reshape(-1, 3)
    if len(C):
        C = C[:: max(1, len(C) // 500)]
        for i in range(0, len(xyz), 4000):
            d = np.sqrt(((xyz[i:i + 4000, None, :] - C[None, :, :]) ** 2).sum(2)).min(1)
            radius[i:i + 4000] = np.minimum(radius[i:i + 4000], 0.002 * d)
    return radius


# ----------------------------------------------------------------------------- display and slides

def display_corners(disp, cams, info):
    """The display's four corners in solve space: given, or worked out from where cameras saw them."""
    if disp.get("corners"):
        return disp["corners"]
    by_name = {c["name"]: c for c in cams}
    seen = []                                               # per view: four (position, R, fx, fy, cx, cy, u, v)
    for v in disp.get("views", []):
        c = by_name.get(str(v.get("camera")))
        if c is None or len(v.get("corners", [])) != 4:
            warn("display view of camera %s left out (camera not in the solve, or not four corners)" % v.get("camera"))
            continue
        fig = np.column_stack([np.array(c["pos"]), c["fx"], c["fy"], c["cx"], c["cy"], c["k1"]])
        R, f = kc.pose_at(c["t"], c["R"], fig, float(v["t"]))
        k = c["width"] / float(v["size"][0]) if v.get("size") else 1.0
        off = 0.5 - float(v.get("first_pixel_centre", 0.5))
        dist = dict(c["dist"], k1=f[7])
        four = []
        for u, w in v["corners"]:
            u, w = (u + off) * k, (w + off) * k
            if any(dist.values()):                          # the corners were measured in the real, distorted picture
                u, w = kc.undistort(u, w, f[3], f[4], f[5], f[6], dist)
            four.append((f[:3], R, f[3], f[4], f[5], f[6], u, w))
        seen.append(four)

    def positions(views):
        return len({tuple(np.round(four[0][0], 6)) for four in views})

    if positions(seen) < 2:
        return None
    dropped = 0
    while True:
        out, res = [], np.zeros(len(seen))
        for i in range(4):
            X, r = kc.triangulate([four[i] for four in seen])
            out.append(X.tolist())
            res = np.maximum(res, r)
        bad = int(np.argmax(res))                           # one view far off the others: measured wrongly; try without it
        rest = seen[:bad] + seen[bad + 1:]
        if res[bad] <= 5.0 or len(seen) <= 2 or positions(rest) < 2:
            break
        seen, dropped = rest, dropped + 1
    worst = float(res.max())
    info["display"] = {"corners": out, "from": "%d views from %d positions" % (len(seen), positions(seen)), "worst_px": worst,
                       "views_left_out": dropped}
    if worst > 3.0:
        warn("the display's corners disagree between cameras by up to %.1f px" % worst)
    return out


def still_time(cam, a, b):
    """A moment between a and b at which the camera's pose is known, not guessed between two
    solved poses: inside a stretch where it holds still, or at a solved pose. None when there is none."""
    t = cam["t"]
    if len(t) == 1:
        return 0.5 * (a + b)                                # one pose: the camera never moves
    for i in range(len(t) - 1):
        same = np.allclose(cam["R"][i], cam["R"][i + 1], atol=1e-9) and np.allclose(cam["pos"][i], cam["pos"][i + 1], atol=1e-9) \
            and abs(cam["fx"][i] - cam["fx"][i + 1]) < 1e-9
        lo, hi = max(a, t[i]), min(b, t[i + 1])
        if same and lo <= hi:
            return 0.5 * (lo + hi)
    return next((float(x) for x in t if a <= x <= b), None)


def slides_from_tool(sj, cams):
    """The slide tool's event file (evslides.py event) -> the small form used here: one entry per
    slide shown, and the display's corners as the solved cameras saw them."""
    deck = (sj.get("deck") or {}).get("folder") or ""
    slides = []
    shown = sorted(sj.get("timeline", []), key=lambda e: e["start"])
    for i, e in enumerate(shown):
        img = e.get("image_path") or (os.path.join(deck, e["image"]) if e.get("image") else None)
        label = ("page %s" % e["page"]) if e.get("page") is not None else (e.get("image") or "slide")
        slides.append({"t": float(e["start"]), "image": img, "label": label})
        nxt = shown[i + 1]["start"] if i + 1 < len(shown) else None
        if e.get("end") is not None and (nxt is None or nxt - e["end"] > 1.0):
            slides.append({"t": float(e["end"]), "image": None})          # nothing known to be shown until the next one
    views = []
    for rec in sj.get("recordings", []):
        names = {os.path.basename(f) for f in rec.get("files", [])}
        cam = next((c for c in cams if names & set(c["files"])), None)
        if cam is None:
            continue
        found = []
        for s in rec.get("corner_stretches", []):
            how = str(s.get("how", ""))
            if len(s.get("quad") or []) != 4 or "c" in how or "x" in how:    # cut by the picture's edge, or the whole picture: not the display's corners
                continue
            t = still_time(cam, float(s["start"]), float(s["end"]))
            if t is not None:                                               # placed by matching the page first, then the most samples
                found.append((0 if ("f" in how or "s" in how) else 1, -int(s.get("samples", 1)), t, s["quad"]))
        for _, _, t, quad in sorted(found, key=lambda x: x[:3])[:8]:         # the best measured ones
            views.append({"camera": cam["name"], "t": t, "corners": quad, "size": rec.get("size"), "first_pixel_centre": 0.0})
    return {"display": {"views": views}, "slides": slides}


def build_display(scene, sj, base, out_dir, coll, parent, info, cams=()):
    corners = display_corners(sj.get("display") or {}, cams, info)
    if not corners or len(corners) != 4:
        warn("the slide file gives no display corners (or views from two positions); no display was made")
        return None
    entries = sorted(sj.get("slides", []), key=lambda e: e["t"])
    # one numbered copy of each picture: 0001 is the blank, then the slides in order of first use
    files, index = [], {}
    for e in entries:
        img = e.get("image")
        if img and img not in index:
            p = img if os.path.isabs(img) else os.path.join(base, img)
            if not os.path.isfile(p):
                warn("slide picture not found: %s" % p)
                e["image"] = None
                continue
            index[img] = len(files) + 2
            files.append(p)
    sdir = os.path.join(out_dir, "slides")
    os.makedirs(sdir, exist_ok=True)
    exts = {os.path.splitext(p)[1].lower() for p in files}
    ext = exts.pop() if len(exts) == 1 else ".png"
    fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}.get(ext)
    if fmt is None:
        ext, fmt = ".png", "PNG"
    size = (16, 9)
    for i, p in enumerate(files):
        dst = os.path.join(sdir, "slide_%04d%s" % (i + 2, ext))
        if os.path.splitext(p)[1].lower() == ext:
            shutil.copyfile(p, dst)
        else:                                               # mixed types: rewrite through Blender
            im = bpy.data.images.load(p)
            im.file_format = fmt
            im.save(filepath=dst)
            bpy.data.images.remove(im)
    if files:
        probe = bpy.data.images.load(os.path.join(sdir, "slide_0002" + ext))
        size = tuple(probe.size)
        bpy.data.images.remove(probe)
    blank = bpy.data.images.new("k3d_blank", size[0], size[1], alpha=False)
    blank.generated_color = (0, 0, 0, 1)
    blank.file_format = fmt
    blank.filepath_raw = os.path.join(sdir, "slide_0001" + ext)
    blank.save()
    bpy.data.images.remove(blank)

    # the panel: corners are top-left, top-right, bottom-right, bottom-left
    me = bpy.data.meshes.new("display")
    me.from_pydata([tuple(map(float, c)) for c in corners], [], [(3, 2, 1, 0)])
    uv = me.uv_layers.new(name="UVMap")
    for li, (u, v) in zip(me.polygons[0].loop_indices, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[li].uv = (u, v)
    ob = bpy.data.objects.new("display", me)
    ob.parent = parent
    coll.objects.link(ob)
    mat, tex = emission_material("display_slides", image_node=True)
    mat.use_backface_culling = False
    me.materials.append(mat)
    img = bpy.data.images.load(os.path.join(sdir, "slide_0001" + ext))
    img.name = "k3d_slides"
    img.source = "SEQUENCE"
    tex.image = img
    tex.extension = "EXTEND"
    tex.interpolation = "Linear"
    iu = tex.image_user
    iu.frame_duration = 1            # with one frame that repeats, the file shown is number 1 + offset
    iu.frame_start = 1
    iu.use_cyclic = True
    iu.use_auto_refresh = True
    iu.frame_offset = 0
    frames, offs, shown = [1.0], [0.0], []
    for e in entries:
        f = max(1.0, math.ceil(kc.frame_of(scene, e["t"]) - 1e-6))      # first frame at or after the change
        n = index.get(e.get("image"), 1)
        if f == frames[-1]:
            offs[-1] = n - 1.0
        else:
            frames.append(float(f)); offs.append(n - 1.0)
        shown.append({"t": e["t"], "frame": int(f), "file": "slides/slide_%04d%s" % (n, ext), "image": e.get("image")})
    kc.set_keys(iu, "frame_offset", frames, offs, interp="CONSTANT")
    ob["k3d_slides"] = json.dumps(shown)
    info["slides"] = {"pictures": len(files), "changes": len(entries), "folder": sdir}
    return ob


# ----------------------------------------------------------------------------- pictures with depth, people

def picture_material(name, tex_node_names, image, uv_names):
    """Emission from a picture; with a second name, the picture's other half is how solid it is."""
    m, tex = emission_material(name, image_node=True)
    nt = m.node_tree
    tex.name, tex.image, tex.extension, tex.interpolation = tex_node_names[0], image, "EXTEND", "Linear"
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = uv_names[0]
    nt.links.new(uv.outputs[0], tex.inputs[0])
    m.use_backface_culling = False
    return m, tex


def mesh_from_arrays(name, verts, faces, uvs, coll, parent):
    """verts N x 3, faces M x 3 or M x 4, uvs {layer name: N x 2 per vertex (v up)}"""
    me = bpy.data.meshes.new(name)
    k = faces.shape[1]
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", np.asarray(faces, np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, k, dtype=np.int32))
    for lname, uv in uvs.items():
        layer = me.uv_layers.new(name=lname)
        layer.data.foreach_set("uv", np.asarray(uv, np.float32)[np.asarray(faces).ravel()].ravel())
    me.update(calc_edges=True)
    ob = bpy.data.objects.new(name, me)
    ob.parent = parent
    coll.objects.link(ob)
    return ob


def build_relief(path, coll, parent, info, hidden):
    """A real picture on the depth it was taken at (k3d_relief.py): looks right from near the place of
    the camera that took it, and only from there."""
    z = np.load(path, allow_pickle=False)
    name = "relief." + str(z["name"])
    pic = os.path.join(os.path.dirname(os.path.abspath(path)), str(z["picture"]))
    img = bpy.data.images.load(pic)
    ob = mesh_from_arrays(name, z["verts"], z["faces"], {"UVMap": z["uv"]}, coll, parent)
    m, _ = picture_material(name, ["Picture"], img, ["UVMap"])
    ob.data.materials.append(m)
    ob.hide_render = hidden
    ob.hide_viewport = hidden
    info.setdefault("reliefs", []).append({"name": name, "file": path, "vertices": int(len(z["verts"])), "shown": not hidden})
    return ob


def build_figure(scene, path, place, cams, files, coll, parent, up, info, bright=False, gain=1.0):
    """A person cut out of one camera's recording (evpeople.py layer) as a flat figure at the person's
    real place. The figure stands on an upright plane that faces the camera which filmed it, at the
    distance where the person stood; from that camera it therefore looks exactly as filmed.
    place: rows of event time and a point of the person (x, y, z) in solve space."""
    L = load_json(path)
    src = os.path.basename(L["source"])
    cam = next((c for c in cams if src in c["files"]), None)
    if cam is None:
        warn("figure %s left out: the camera that filmed %s is not in the solve" % (path, src))
        return None
    fa, fb = str(L["fps"]).split("/") if "/" in str(L["fps"]) else (L["fps"], 1)
    fps = float(fa) / float(fb)
    delay = next((f["picture_offset"] for f in files if f["name"] == src), 0.0)
    t0 = float(L["t0"]) + delay                                            # the layer's times are the sound clock's; the picture comes this much later
    n = int(L["frames"])
    t1 = t0 + n / fps
    if abs(fps / kc.scene_fps(scene) - 1) > 1e-4:
        warn("figure %s has %.3f frames a second, the scene %.3f: it will run out of step" % (path, fps, kc.scene_fps(scene)))
    fig = np.column_stack([np.array(cam["pos"]), cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam["k1"]])
    Ra, va = kc.pose_at(cam["t"], cam["R"], fig, t0)
    Rb, vb = kc.pose_at(cam["t"], cam["R"], fig, t1)
    if np.abs(Ra - Rb).max() > 1e-4 or np.abs(va[:3] - vb[:3]).max() > 1e-4 or abs(va[3] - vb[3]) > 0.5:
        warn("figure %s: its camera moved while it was filmed; the figure is placed for the first frame" % path)
    C = va[:3]
    P = np.array(load_json(place)["rows"], float)[:, :4]
    P = P[(P[:, 0] > t0 - 5) & (P[:, 0] < t1 + 5)]
    if not len(P):
        warn("figure %s left out: %s does not say where the person was then" % (path, place))
        return None
    nrm = P[:, 1:4].mean(0) - C                                             # from the camera to the person, made level
    nrm -= up * (nrm @ up)
    nrm /= np.linalg.norm(nrm)
    dist = (P[:, 1:4] - C) @ nrm
    tk = np.arange(t0, t1 + 0.25, 0.5)
    dk = np.array([np.median(dist[np.argsort(np.abs(P[:, 0] - t))[:5]]) for t in tk])      # five nearest measurements
    dk = np.convolve(np.pad(dk, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    x0, y0, w, h = L.get("crop") or [0, 0] + list(L["source_size"])
    nx, ny = 32, 20                                                         # fine enough for the lens's distortion and perspective
    gx, gy = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))
    k = cam["width"] / float(L["source_size"][0])
    dd = dict(cam["dist"], k1=va[7])
    verts = []
    for a, b in zip(gx.ravel(), gy.ravel()):
        u, v = (x0 + a * w) * k, (y0 + b * h) * k
        if any(dd.values()):
            u, v = kc.undistort(u, v, va[3], va[4], va[5], va[6], dd)
        d = Ra.T @ np.array([(u - va[5]) / va[3], (v - va[6]) / va[4], 1.0])
        verts.append(d / (d @ nrm))                                         # on the plane one unit from the camera
    i = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)[None]).ravel()
    faces = np.stack([i, i + 1, i + nx + 2, i + nx + 1], axis=1)
    half = 0.25 / w                                                         # stay off the seam between the two halves
    uc = np.clip(gx.ravel() * 0.5, 0, 0.5 - half)
    um = np.clip(0.5 + gx.ravel() * 0.5, 0.5 + half, 1)
    vv = 1 - gy.ravel()
    name = "figure." + os.path.splitext(os.path.basename(path))[0]
    ob = mesh_from_arrays(name, np.array(verts), faces, {"colour": np.stack([uc, vv], 1), "matte": np.stack([um, vv], 1)}, coll, parent)
    film = L["packed"]
    if bright and (L.get("bright") or {}).get("file"):
        film = L["bright"]["file"]
    film = os.path.join(os.path.dirname(os.path.abspath(path)), film)
    first = int(round(kc.frame_of(scene, t0)))
    imgs = []
    for space in ("sRGB", "Non-Color"):
        im = bpy.data.images.load(film, check_existing=False)
        im.source = "MOVIE"
        im.colorspace_settings.name = space
        imgs.append(im)
    m, tex = picture_material(name, ["Film"], imgs[0], ["colour"])
    nt = m.node_tree
    em = next(nd for nd in nt.nodes if nd.type == "EMISSION")
    em.inputs["Strength"].default_value = gain
    out = next(nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL")
    matte = nt.nodes.new("ShaderNodeTexImage")
    matte.name, matte.image, matte.extension = "Matte", imgs[1], "EXTEND"
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "matte"
    nt.links.new(uv.outputs[0], matte.inputs[0])
    clear, mix = nt.nodes.new("ShaderNodeBsdfTransparent"), nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(matte.outputs["Color"], mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    for nd in (tex, matte):
        iu = nd.image_user
        iu.frame_duration, iu.frame_start, iu.frame_offset, iu.use_cyclic, iu.use_auto_refresh = n, first, 0, False, True
    ob.data.materials.append(m)
    ob.location = C.tolist()
    pk = np.array([np.median(P[np.argsort(np.abs(P[:, 0] - t))[:5], 1:4], axis=0) for t in tk])
    ob["k3d_place"] = json.dumps({"t": tk.tolist(), "p": np.round(pk, 4).tolist()})      # for a shot that turns the figure
    kc.set_keys(ob, "scale", [kc.frame_of(scene, t) for t in tk], np.repeat(dk[:, None], 3, axis=1))
    for prop in ("hide_render", "hide_viewport"):                           # there only while the film runs
        for fr, off in ((1, True), (first, False), (first + n, True)):
            setattr(ob, prop, off)
            ob.keyframe_insert(prop, frame=fr)
    info.setdefault("figures", []).append({"name": ob.name, "file": film, "camera": cam["name"], "t0": t0, "t1": t1, "first_frame": first,
                                           "picture_offset": delay, "distance": [float(dk.min()), float(dk.max())]})
    return ob


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(prog="k3d_scene", description="Build a Blender scene of a rebuilt event.")
    ap.add_argument("--event"); ap.add_argument("--solve"); ap.add_argument("--cameras")
    ap.add_argument("--room"); ap.add_argument("--room-as", default="auto", choices=["auto", "splats", "points", "mesh"])
    ap.add_argument("--slides"); ap.add_argument("--audio", action="append", default=[])
    ap.add_argument("--fps"); ap.add_argument("--t0", type=float); ap.add_argument("--t1", type=float)
    ap.add_argument("--up", default="auto", choices=["auto", "none"])
    ap.add_argument("--mix", default="linear", choices=["linear", "display"])
    ap.add_argument("--frame-times", help="JSON {image name: event seconds}, for a solve with no cameras.json")
    ap.add_argument("--relief", action="append", default=[]); ap.add_argument("--figure", action="append", default=[])
    ap.add_argument("--place"); ap.add_argument("--figure-bright", action="store_true"); ap.add_argument("--figure-gain", type=float, default=1.0)
    ap.add_argument("--shot", action="append", default=[]); ap.add_argument("--trainer-blur")
    ap.add_argument("--report"); ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args(kc.script_args())
    out_blend = os.path.abspath(a.output)
    out_dir = os.path.dirname(out_blend)
    os.makedirs(out_dir, exist_ok=True)
    info = {"blender": bpy.app.version_string, "blend": out_blend}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Event"

    # --- clock
    files = []
    if a.event:
        ev = load_json(a.event)
        files = event_files(ev)
    if a.fps:
        fps = parse_fps(a.fps)
    else:                                    # the frame rate that most of the video was shot at
        total = {}
        for f in files:
            if f["fps"] > 0:
                total[f["fps"]] = total.get(f["fps"], 0.0) + (f["t1"] - f["t0"])
        fps = max(sorted(total), key=lambda k: total[k]) if total else 30000 / 1001
    scene.render.fps = int(round(fps))
    scene.render.fps_base = scene.render.fps / fps
    scene["k3d_fps"] = float(fps)                           # Blender keeps fps_base in single precision

    # --- cameras (read first: they can set the time range and the world)
    colmap = kc.read_colmap(a.solve) if a.solve else None
    cj_path = a.cameras or (os.path.join(a.solve, "cameras.json") if a.solve else None)
    cj = load_json(cj_path) if cj_path and os.path.isfile(cj_path) else None
    if cj and "recordings" in cj and "cameras" not in cj:      # the solve tool's own file: already in the room's frame, z up
        cams = cameras_from_views(cj, colmap, files)
        info["solve_units"] = cj.get("units")
        cj = {"world": cj.get("world", np.eye(4).tolist())}
    elif cj:
        cams = cameras_from_json(cj, colmap)
    elif colmap:
        cams = cameras_from_colmap(colmap, load_json(a.frame_times) if a.frame_times else None)
        warn("no cameras.json: cameras come from the COLMAP model alone")
    else:
        cams = []
        warn("no camera solve given: the scene has no cameras")

    ts = [f["t0"] for f in files] + [t for c in cams for t in c["t"] if t is not None]
    te = [f["t1"] for f in files] + [t for c in cams for t in c["t"] if t is not None]
    t0 = a.t0 if a.t0 is not None else (min(ts) if ts else 0.0)
    t1 = a.t1 if a.t1 is not None else (max(te) if te else t0 + 10.0)
    scene["k3d_t0"] = float(t0)
    scene["k3d_version"] = kc.VERSION
    scene.frame_start = 1
    scene.frame_end = max(2, int(math.ceil(kc.frame_of(scene, t1))))
    scene.frame_set(1)
    for c in cams:
        if c.get("untimed"):
            c["t"] = [t0 + i for i in range(len(c["t"]))]

    # --- world: solve space -> scene space
    Wm = None
    if cj and cj.get("world") is not None:
        w = cj["world"]
        Wm = np.array(w.get("matrix") if isinstance(w, dict) else w, float).reshape(4, 4)
        info["world"] = "from cameras.json"
    elif a.up == "auto" and cams:
        Wm = up_from_cameras(cams)
        info["world"] = "turned so that the cameras' up is Z; size not known"
    else:
        Wm = np.eye(4)
        info["world"] = "solve axes kept"
    root = kc.collection("k3d")
    world = bpy.data.objects.new(kc.WORLD, None)
    world.empty_display_type = "ARROWS"
    world.matrix_world = Matrix(Wm.tolist())
    root.objects.link(world)
    scale = float(np.cbrt(abs(np.linalg.det(Wm[:3, :3]))))

    # --- room
    room = None
    c_room = kc.collection("Room", root)
    room_path = a.room
    if room_path and os.path.isdir(room_path):
        room_path = next((os.path.join(room_path, n) for n in ("room.ply", "room.spz", "point_cloud.ply", "splats.ply")
                          if os.path.isfile(os.path.join(room_path, n))), None)
        if room_path is None:
            warn("no room file found in %s" % a.room)
    if room_path:
        room = build_room(os.path.abspath(room_path), a.room_as, c_room, world, info)
    if colmap is not None and len(colmap["xyz"]):
        sp = make_points("sparse_points", colmap["xyz"].astype(np.float32), colmap["rgb"] / 255.0,
                         sparse_radius(colmap["xyz"], cams), kc.collection("Sparse", root), world)
        info["sparse_points"] = len(colmap["xyz"])
        if room is None:
            info["room_kind"], info["room_count"] = "sparse points", len(colmap["xyz"])
        else:
            sp.hide_render = True                           # a guide for the eye only
            sp.hide_viewport = True
    elif room is None:
        warn("no room: neither --room nor sparse points in the solve")

    if a.trainer_blur and kc.is_splats(room) and cams:
        px2, _, tw = a.trainer_blur.partition("@")
        d = kc.splats_read(room.data)
        Bm = np.array(room.matrix_basis, float)
        d, info["trainer_blur"] = kc.widen_splats(d, d["position"].astype(float) @ Bm[:3, :3].T + Bm[:3, 3],
                                                  [(c["pos"][i], c["R"][i], c["fx"][i], c["width"], c["height"]) for c in cams for i in range(len(c["t"]))],
                                                  float(px2), float(tw or 960))
        kc.splats_write(room.data, d)

    # --- how big is the scene (for clipping and camera icons)
    pts = [np.array(c["pos"]) for c in cams]
    if colmap is not None and len(colmap["xyz"]):
        pts.append(colmap["xyz"])
    pts += [np.load(p)["verts"][::50] for p in a.relief]
    if room is not None:
        pts.append(np.array([list(v) for v in room.bound_box]) @ np.array(room.matrix_basis)[:3, :3].T
                   + np.array(room.matrix_basis)[:3, 3])
    allp = np.concatenate(pts) if pts else np.zeros((1, 3))
    lo, hi = np.percentile(allp, 2, axis=0), np.percentile(allp, 98, axis=0)
    extent = max(float(np.linalg.norm(hi - lo)) * scale, 1e-3)          # in scene units

    # --- cameras
    c_cams = kc.collection("Cameras", root)
    info["cameras"] = []
    for c in cams:
        ob = kc.make_camera("cam." + c["name"], c["width"], c["height"], c_cams, world)
        keyed = kc.key_camera(scene, ob, c["t"], c["pos"], c["R"], c["fx"], c["fy"], c["cx"], c["cy"])
        ob.data.clip_start, ob.data.clip_end = extent / 2000.0, extent * 50.0
        ob.data.display_size = extent / 40.0 / max(scale, 1e-9)
        ob["k3d_files"] = json.dumps(c["files"])
        ob["k3d_distortion"] = json.dumps(c["dist"])
        if any(c["k1"]) and len(set(c["k1"])) > 1:          # a zoom lens: the first distortion term over time
            ob["k3d_k1"] = json.dumps([[float(t) for t in c["t"]], [float(k) for k in c["k1"]]])
        if c.get("images"):                                 # which solved picture each pose came from, and its time
            ob["k3d_images"] = json.dumps([[n, t] for n, t in zip(c["images"], c["t"]) if n])
        ob["k3d_t_first"], ob["k3d_t_last"] = float(c["t"][0]), float(c["t"][-1])
        if c["dist"]:
            warn("camera %s has lens distortion %s; Blender's picture is the undistorted one" % (c["name"], c["dist"]))
        info["cameras"].append({"name": ob.name, "poses": len(c["t"]), "keyed": keyed, "files": c["files"],
                                "t_first": c["t"][0], "t_last": c["t"][-1]})
    if cams:
        scene.camera = bpy.data.objects["cam." + cams[0]["name"]]
        kc.use_camera(scene, scene.camera)

    # --- display
    if a.slides:
        sj = load_json(a.slides)
        if "timeline" in sj and "slides" not in sj:         # the slide tool's own event file
            sj = slides_from_tool(sj, cams)
        build_display(scene, sj, os.path.dirname(os.path.abspath(a.slides)), out_dir, kc.collection("Display", root), world, info, cams)
    # --- pictures with depth, people, camera moves
    for p in a.relief:
        build_relief(p, kc.collection("Relief", root), world, info, hidden=room is not None)
    if a.figure and not a.place:
        kc.die("--figure needs --place: where the person was, over time")
    up_solve = Wm[:3, :3].T @ np.array([0.0, 0.0, 1.0]) / max(scale, 1e-12)
    for p in a.figure:
        build_figure(scene, p, a.place, cams, files, kc.collection("People", root), world, up_solve, info, a.figure_bright, a.figure_gain)
    kc.collection("Shots", root)
    bpy.context.view_layer.update()
    for p in a.shot:
        import k3d_render                                   # the same reader as for a render of a shot file
        sh = load_json(p)
        ob = k3d_render.path_camera(scene, sh, sh.get("size") or (1920, 1080))
        info.setdefault("shots", []).append({"name": ob.name, "file": p, "t": [ob["k3d_t_first"], ob["k3d_t_last"]]})
        scene.timeline_markers.new(ob.name, frame=int(round(kc.frame_of(scene, ob["k3d_t_first"]))))

    # --- markers
    marks = []
    for f in files:
        if f["fps"] > 0:
            marks.append((kc.frame_of(scene, f["t0"]), f["name"]))
    if a.slides:
        k = 0
        for e in sorted(sj.get("slides", []), key=lambda e: e["t"]):
            k += 1
            label = e.get("label") or ("slide %s" % (e.get("number", k)) if e.get("image") else "slide off")
            marks.append((kc.frame_of(scene, e["t"]), label))
    for fr, name in sorted(marks):
        scene.timeline_markers.new(name, frame=int(round(fr)))
    info["markers"] = len(marks)

    # --- sound
    sounds = []
    for spec in a.audio:
        p, _, at = spec.rpartition("@") if "@" in spec and not os.path.isfile(spec) else (spec, "", "")
        sounds.append((os.path.abspath(p), float(at) if at else t0))
    if not a.audio:
        sounds = [(f["file"], f["audio_t0"]) for f in files if f["is_ref"]]
    se = scene.sequence_editor_create()
    strips = se.strips if hasattr(se, "strips") else se.sequences
    info["sound"] = []
    for i, (p, at) in enumerate(sounds):
        if not os.path.isfile(p):
            warn("sound file not found: %s" % p)
            continue
        fr = int(round(kc.frame_of(scene, at)))
        st = strips.new_sound(os.path.basename(p), p, i + 1, fr)
        info["sound"].append({"file": p, "t": at, "frame": fr, "channel": i + 1})
    scene.render.ffmpeg.audio_codec = "AAC"

    # --- look: show the recorded colours as they are, on black
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    wd = bpy.data.worlds.new("k3d_black")
    wd.color = (0, 0, 0)
    if wd.node_tree is not None:
        for nd in wd.node_tree.nodes:
            if nd.type == "BACKGROUND":
                nd.inputs[0].default_value = (0, 0, 0, 1)
    scene.world = wd
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.cycles.max_bounces = 0
    scene.cycles.transparent_max_bounces = 64
    scene.render.use_persistent_data = True
    scene["k3d_inputs"] = json.dumps({"event": a.event, "solve": a.solve, "cameras": cj_path if cj else None,
                                      "room": room_path, "slides": a.slides, "audio": [s[0] for s in sounds]})
    info["mix"] = a.mix
    if a.mix == "display":                  # the whole scene, window included, mixes half-clear splats as splat trainers do
        m = kc.display_mixing(scene)
        info["mix_report"] = m
        if m["not_converted"]:
            warn("--mix display: these will look too dark (no picture texture to pass through): %s" % ", ".join(m["not_converted"][:12]))
        if not m["splats"]:
            warn("--mix display: the scene has no splats; nothing gains from it")

    bpy.context.preferences.filepaths.save_version = 0      # no scene.blend1 beside the result
    bpy.ops.wm.save_as_mainfile(filepath=out_blend, relative_remap=True)
    try:                                   # paths relative to the .blend, so it opens from Windows and from WSL
        bpy.ops.file.make_paths_relative()
        bpy.ops.wm.save_mainfile()
    except Exception as e:
        warn("could not make file paths relative: %s" % e)

    info.update({"fps": fps, "t0": t0, "t1": t1, "frame_end": scene.frame_end, "scale": scale,
                 "world_matrix": Wm.tolist(), "warnings": WARN})
    if a.report:
        with open(a.report, "w") as f:
            json.dump(info, f, indent=1, default=str)
    print("k3d_scene: wrote %s: %d cameras, room %s (%s), frames 1-%d at %.3f fps, %d markers, %d sound strips"
          % (out_blend, len(cams), info.get("room_kind", "none"), info.get("room_count", 0), scene.frame_end, fps,
             len(marks), len(info["sound"])), flush=True)


if __name__ == "__main__":
    main()
