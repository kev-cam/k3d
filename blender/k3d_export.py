# SPDX-License-Identifier: GPL-3.0-or-later
"""k3d_export - take back out of a Blender scene what was decided in it.

  blender -b -P blender/k3d_export.py -- --blend SCENE.blend --list
  blender -b -P blender/k3d_export.py -- --blend SCENE.blend --camera NAME --path SHOT.json [--t T T2] [--step S]
  blender -b -P blender/k3d_export.py -- --blend SCENE.blend --room ROOM.ply

  --list            print what is in the scene as JSON: cameras, removal boxes, room, clock
                    (one line starting K3D_LIST; with --report FILE also written to that file)
  --camera NAME     a camera in the scene: a real one, a shot, or one the owner placed and animated
  --path SHOT.json  write that camera's path in the format k3d_render.py reads (solve space, with
                    position, rotation q and lens in pixels at each step), so another renderer can follow it
  --t T T2          event times to cover (default: the camera's own keys, or the whole scene)
  --step S          seconds between samples (default: one frame)
  --room ROOM.ply   write the room's splats as a standard 3DGS .ply in solve space, without the splats
                    inside a "remove*" box or outside every "keep*" box. Extra per-splat numbers that
                    came in with the room file are written too. ROOM.ply.keep.u8 gets one byte per
                    splat of the scene, in order (1 = written), so side files can be cut the same way.
                    Blender 5.3 cannot write splats itself.
  --keep-removed    with --room: write every splat, ignoring the boxes
"""
import argparse, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
import k3d_common as kc


def key_range(ob):
    """First and last keyed frame of an object and its data, or None."""
    lo, hi = None, None
    for idb in (ob, ob.data):
        ad = getattr(idb, "animation_data", None)
        if ad is None or ad.action is None:
            continue
        for fc in kc.fcurves_of(idb):
            a, b = fc.range()
            lo = a if lo is None else min(lo, a)
            hi = b if hi is None else max(hi, b)
    return (lo, hi) if lo is not None else None


def listing(scene):
    cams = []
    for o in bpy.data.objects:
        if o.type != "CAMERA":
            continue
        kr = key_range(o)
        kind = "real" if o.name.startswith("cam.") else "shot" if o.name.startswith("shot.") else "placed by hand"
        cams.append({"name": o.name, "kind": kind, "files": json.loads(o.get("k3d_files", "[]")),
                     "images": json.loads(o.get("k3d_images", "[]")),
                     "size": [int(o.get("k3d_width", scene.render.resolution_x)), int(o.get("k3d_height", scene.render.resolution_y))],
                     "t": [kc.time_of(scene, kr[0]), kc.time_of(scene, kr[1])] if kr else None})
    room = bpy.data.objects.get("room")
    return {"blend": bpy.data.filepath, "fps": kc.scene_fps(scene), "t0": scene["k3d_t0"],
            "t1": kc.time_of(scene, scene.frame_end), "cameras": cams,
            "removal_boxes": [o.name for o in kc.edit_boxes()[0]], "keep_boxes": [o.name for o in kc.edit_boxes()[1]],
            "room": None if room is None else {"kind": "splats" if kc.is_splats(room) else room.type.lower(),
                                               "count": len(room.data.points) if room.type == "POINTCLOUD" else len(room.data.vertices)},
            "markers": [{"name": m.name, "t": kc.time_of(scene, m.frame)} for m in sorted(scene.timeline_markers, key=lambda m: m.frame)]}


def export_path(scene, ob, out, span, step):
    kr = key_range(ob)
    if span is None:
        span = (kc.time_of(scene, kr[0]), kc.time_of(scene, kr[1])) if kr else (kc.time_of(scene, scene.frame_current),) * 2
    step = step or 1.0 / kc.scene_fps(scene)
    n = max(1, int(math.floor((span[1] - span[0]) / step + 1e-6)) + 1)
    keys = []
    for i in range(n):
        t = span[0] + i * step
        kc.go_to_time(scene, t)
        st = kc.camera_state(scene, ob)
        keys.append({"t": t, "position": st["position"], "q": st["q"], "fx": st["fx"], "fy": st["fy"], "cx": st["cx"], "cy": st["cy"]})
    shot = {"name": ob.name.split(".", 1)[-1], "space": "solve", "size": [st["width"], st["height"]], "interp": "linear",
            "from_camera": ob.name, "keys": keys}
    with open(out, "w") as f:
        json.dump(shot, f, indent=1)
    print("k3d_export: %d keys of camera %s, t=%.3f to %.3f -> %s" % (n, ob.name, span[0], span[1], out), flush=True)


def export_room(out, keep_removed):
    room = bpy.data.objects.get("room")
    if not kc.is_splats(room):
        kc.die("the scene's room is not made of splats")
    d = kc.splats_read(room.data)
    if bpy.context.scene.get("k3d_mix") == "display":     # the scene holds colours changed for display mixing: write the real ones
        d = kc.splats_from_display_mixing(d)
    B = np.array(room.matrix_basis, float)
    s = float(np.cbrt(abs(np.linalg.det(B[:3, :3]))))
    Rb = B[:3, :3] / s
    pos = d["position"].astype(float) @ B[:3, :3].T + B[:3, 3]
    quat = d["rotation"].astype(float)
    scale = (d["scale0"] if d.get("scale0") is not None else d["scale"]).astype(float) * s     # the file's own sizes, not the widened ones
    moved = not np.allclose(B, np.eye(4), atol=1e-9)
    if moved:                                              # the room object was turned or moved: bake it in
        qb = kc.rotmat_to_qvec(Rb)
        w1, x1, y1, z1 = qb
        w2, x2, y2, z2 = quat.T
        quat = np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=1)
        if d["sh"] is not None and not np.allclose(Rb, np.eye(3), atol=1e-6):
            print("k3d_export: warning: the room was turned; its view-dependent colour terms were not turned with it")
    keep = np.ones(len(pos), bool) if keep_removed else ~kc.removal_mask(pos)
    kc.write_splat_ply(out, pos[keep], d["base"][keep, :3], d["base"][keep, 3], scale[keep], quat[keep],
                       None if d["sh"] is None else d["sh"][keep], {n: v[keep] for n, v in d["extra"].items()})
    keep.astype(np.uint8).tofile(out + ".keep.u8")        # one byte per splat of the scene, in order: 1 = written
    print("k3d_export: %d splats (%d left out by remove/keep boxes) -> %s" % (keep.sum(), (~keep).sum(), out), flush=True)


def main():
    ap = argparse.ArgumentParser(prog="k3d_export", description="Export camera paths and the edited room from a k3d scene.")
    ap.add_argument("--blend"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--camera"); ap.add_argument("--path"); ap.add_argument("--t", type=float, nargs=2)
    ap.add_argument("--step", type=float); ap.add_argument("--room"); ap.add_argument("--keep-removed", action="store_true")
    ap.add_argument("--report")
    a = ap.parse_args(kc.script_args())
    if a.blend:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    scene = bpy.context.scene
    if "k3d_t0" not in scene:
        kc.die("this is not a scene made by k3d_scene.py (give --blend)")
    if a.list:
        ls = listing(scene)
        print("K3D_LIST " + json.dumps(ls), flush=True)
        if a.report:
            with open(a.report, "w") as f:
                json.dump(ls, f, indent=1)
    if a.path:
        ob = bpy.data.objects.get(a.camera or "") or bpy.data.objects.get("cam." + (a.camera or ""))
        if ob is None or ob.type != "CAMERA":
            kc.die("no camera called %s; the scene has: %s" % (a.camera, ", ".join(o.name for o in bpy.data.objects if o.type == "CAMERA")))
        export_path(scene, ob, os.path.abspath(a.path), tuple(a.t) if a.t else None, a.step)
    if a.room:
        export_room(os.path.abspath(a.room), a.keep_removed)


if __name__ == "__main__":
    main()
