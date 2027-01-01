# SPDX-License-Identifier: GPL-3.0-or-later
"""k3d_render - render a shot of a scene made by k3d_scene.py, from a new camera path or an existing camera.

  blender -b -P blender/k3d_render.py -- --blend SCENE.blend --path SHOT.json -o OUT
  blender -b -P blender/k3d_render.py -- --blend SCENE.blend --camera NAME --t 754.2 -o frame.png

  --path SHOT.json   a camera path (format below). The shot runs from its first key to its last.
  --camera NAME      a camera that is already in the scene: a real one ("cam.<name>") or one the owner made
  --t T [T2]         event time in seconds: one frame at T, or every frame from T to T2
  --times T T ...    separate pictures at these event times (into a folder: 000000.png, 000001.png ...)
  --fps F            frames per second of the output, like 30000/1001 (default: the scene's)
  --size WxH         picture size (default: the path's "size", or the camera's own)
  --engine E         cycles (default), eevee, workbench
  --device D         cpu (default), gpu (Cycles with CUDA), auto (the GPU when Cycles can use it).
                     The GPU is never used unless asked for here; where the GPU is shared, start
                     such a render through the machine's GPU queue (k3d-gpu).
  --samples N        default 64   --denoise   --threads N (default 8)
  --hide NAME ...    leave these objects or collections out of the picture
  --show NAME ...    take these in, although the scene hides them in renders (a relief, for example).
                     A shot file can carry both lists itself: "hide": [...], "show": [...]
  --no-removals      ignore the "remove*" and "keep*" boxes (by default the room's splats inside a
                     remove box, or outside every keep box, are left out)
  --mix M            how half-clear splats are mixed with what is behind them. linear: Blender's own
                     way, in linear light. display: in display values, as splat trainers do, so the
                     picture is the one the splats were fitted to give. Exact for splats with one
                     plain colour each (no view-dependent colour). Meshes without a picture texture
                     come out too dark. Default: the way the scene was built (k3d_scene.py --mix),
                     which is linear unless asked otherwise.
  --transparent      no background: the picture gets an alpha channel
  --keep             save the scene again with the new camera in it (collection "Shots")
  --sound            with a video output: add the scene's sound
  -o OUT             one frame: a picture file. Several: a folder for 000000.png ..., or a video file
                     (.mp4 .mkv .mov; needs ffmpeg). OUT.json lists each frame with its time and camera.

SHOT.json
  {"name": "shot1", "size": [1920, 1080], "space": "solve", "interp": "linear",
   "keys": [{"t": 100.0, "position": [x, y, z], "look_at": [x, y, z], "hfov": 40},
            {"t": 104.0, "position": [x, y, z], "direction": [x, y, z], "roll": 0, "focal_mm": 50},
            {"t": 108.0, "position": [x, y, z], "q": [w, x, y, z], "fx": 1800, "cx": 960, "cy": 540}]}
  "turn_figures": 0 to 1 (default 0): how far a flat figure is turned from the camera that filmed it towards this one
  space     "solve" (default): the camera solve's coordinates. "scene": Blender's, Z up.
  interp    "linear" (default) or "smooth"
  direction one of: look_at (a point), direction (a vector, with optional "up" and "roll" in degrees),
            q (world-to-camera rotation as the solve writes it: w, x, y, z)
  lens      one of: hfov (degrees across the picture), focal_mm (on a 36 mm wide sensor), fx (pixels)
"""
import argparse, json, math, os, shutil, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import bpy
import k3d_common as kc


def parse_fps(s):
    a, _, b = str(s).partition("/")
    return float(a) / float(b) if b else float(a)


def path_camera(scene, shot, size):
    """Make a camera in collection 'Shots' from a shot description. Returns the object."""
    keys = sorted(shot["keys"], key=lambda k: k["t"])
    if not keys:
        kc.die("the shot has no keys")
    w, h = size
    W = kc.world_matrix()
    s = float(np.cbrt(abs(np.linalg.det(W[:3, :3]))))
    Rw = W[:3, :3] / s                                   # solve -> scene, rotation only
    in_scene = shot.get("space", "solve") == "scene"
    up_default = np.array([0.0, 0.0, 1.0]) if in_scene else Rw.T @ np.array([0.0, 0.0, 1.0])
    t, pos, R, fx, fy, cx, cy = [], [], [], [], [], [], []
    for k in keys:
        p = np.asarray(k["position"], float)
        if "q" in k:
            Ri = kc.qvec_to_rotmat(k["q"])
        else:
            if "look_at" in k:
                d = np.asarray(k["look_at"], float) - p
            elif "direction" in k:
                d = np.asarray(k["direction"], float)
            else:
                kc.die("a key needs one of look_at, direction, q")
            if np.linalg.norm(d) < 1e-12:
                kc.die("a key looks at its own position")
            Ri = kc.look_rotation(d, k.get("up", up_default), k.get("roll", 0.0))
        if in_scene:                                      # bring the key into solve space
            p = Rw.T @ (p - W[:3, 3]) / s
            Ri = Ri @ Rw
        if "fx" in k:
            f = float(k["fx"])
        elif "focal_px" in k:
            f = float(k["focal_px"])
        elif "focal_mm" in k:
            f = float(k["focal_mm"]) * w / kc.SENSOR
        elif "hfov" in k:
            f = (w / 2.0) / math.tan(math.radians(float(k["hfov"])) / 2.0)
        else:
            kc.die("a key needs one of hfov, focal_mm, fx")
        t.append(float(k["t"])); pos.append(p); R.append(Ri)
        fx.append(f); fy.append(float(k.get("fy", f)))
        cx.append(float(k.get("cx", w / 2.0))); cy.append(float(k.get("cy", h / 2.0)))
    name = "shot." + str(shot.get("name", "path"))
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old)
    ob = kc.make_camera(name, w, h, kc.collection("Shots", bpy.data.collections.get("k3d")), kc.world_object())
    kc.key_camera(scene, ob, t, pos, R, fx, fy, cx, cy)
    if shot.get("interp", "linear") == "smooth":
        for idb in (ob, ob.data):
            if idb.animation_data and idb.animation_data.action:
                for fc in kc.fcurves_of(idb):
                    for p in fc.keyframe_points:
                        p.interpolation = "BEZIER"
                        p.handle_left_type = p.handle_right_type = "AUTO_CLAMPED"
                    fc.update()
    ref = next((o for o in bpy.data.objects if o.type == "CAMERA" and o.name.startswith("cam.")), None)
    if ref is not None:
        ob.data.clip_start, ob.data.clip_end = ref.data.clip_start, ref.data.clip_end
        ob.data.display_size = ref.data.display_size
    ob["k3d_t_first"], ob["k3d_t_last"] = t[0], t[-1]
    for k in ("hide", "show", "turn_figures"):
        if shot.get(k):
            ob["k3d_" + k] = json.dumps(shot[k])
    return ob


def figure_turns(share):
    """Flat figures (k3d_scene.py --figure) face the camera that filmed them. For a shot from further round, turn
    each about the person's own upright axis by this share (0 to 1) of the angle between the two cameras.
    -> a function to call at every frame with the event time and the camera's position in solve space"""
    from mathutils import Matrix
    Mw = kc.world_matrix()
    up = np.linalg.inv(Mw[:3, :3]) @ np.array([0.0, 0, 1])
    up /= np.linalg.norm(up)
    flat = lambda v: v - up * (v @ up)
    figs = []
    for ob in [o for o in bpy.data.objects if isinstance(o.get("k3d_place"), str)]:
        pivot = bpy.data.objects.new("turn." + ob.name, None)
        bpy.context.scene.collection.objects.link(pivot)
        pivot.parent = ob.parent
        ob.parent = pivot
        pl = json.loads(ob["k3d_place"])
        figs.append((pivot, np.array(ob.location), np.array(pl["t"]), np.array(pl["p"])))

    def turn(t, camera):
        for pivot, C, tk, pk in figs:
            P = np.array([np.interp(t, tk, pk[:, i]) for i in range(3)])
            a, b = flat(C - P), flat(np.asarray(camera) - P)
            angle = share * math.atan2(up @ np.cross(a, b), a @ b)
            T = Matrix.Translation(P.tolist())
            pivot.matrix_basis = T @ Matrix.Rotation(angle, 4, up.tolist()) @ T.inverted()
    return turn


def apply_removals(report, use=True):
    """Drop the room's splats or points that lie inside a 'remove*' box, or outside every 'keep*' box.
    Only in memory: the .blend is not changed. The boxes themselves never show in a render."""
    removers, keepers = kc.edit_boxes()
    room = bpy.data.objects.get("room")
    for o in removers + keepers:
        o.hide_render = True
    if not use or not (removers or keepers) or room is None or room.type != "POINTCLOUD":
        return
    pc = room.data
    B = np.array(room.matrix_basis)
    pos = kc.attr_get(pc, "position", 3).astype(float) @ B[:3, :3].T + B[:3, 3]
    gone = kc.removal_mask(pos)
    report["removed"] = int(gone.sum())
    if not gone.any():
        return
    keep = ~gone
    if kc.is_splats(room):
        d = kc.splats_read(pc)
        d = {k: ({n: v[keep] for n, v in val.items()} if k == "extra" else (val[keep] if val is not None else None))
             for k, val in d.items()}
        kc.splats_write(pc, d)
    else:
        saved = {}
        for a in pc.attributes:
            wdt = {"FLOAT": 1, "FLOAT_VECTOR": 3, "FLOAT_COLOR": 4}.get(a.data_type)
            if wdt:
                buf = np.zeros(len(a.data) * wdt, np.float32)
                a.data.foreach_get({1: "value", 3: "vector", 4: "color"}[wdt], buf)
                saved[a.name] = (a.data_type, buf.reshape(len(a.data), -1)[keep])
        pc.resize(int(keep.sum()))
        for name, (typ, v) in saved.items():
            kc.attr_set(pc, name, typ, v)
    print("k3d_render: left out %d of %d room points (remove/keep boxes)" % (gone.sum(), len(gone)), flush=True)


def main():
    ap = argparse.ArgumentParser(prog="k3d_render", description="Render a shot of a k3d scene.")
    ap.add_argument("--blend"); ap.add_argument("--path"); ap.add_argument("--camera")
    ap.add_argument("--t", type=float, nargs="+"); ap.add_argument("--times", type=float, nargs="+")
    ap.add_argument("--fps"); ap.add_argument("--size")
    ap.add_argument("--engine", default="cycles"); ap.add_argument("--device", default="cpu", choices=["cpu", "gpu", "cuda", "auto"])
    ap.add_argument("--samples", type=int); ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--hide", nargs="*", default=[]); ap.add_argument("--show", nargs="*", default=[]); ap.add_argument("--no-removals", action="store_true")
    ap.add_argument("--transparent", action="store_true"); ap.add_argument("--keep", action="store_true")
    ap.add_argument("--sound", action="store_true"); ap.add_argument("--mix", choices=["linear", "display"])
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args(kc.script_args())
    if a.blend:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
    scene = bpy.context.scene
    if "k3d_t0" not in scene:
        kc.die("this is not a scene made by k3d_scene.py (give --blend)")
    if bool(a.path) == bool(a.camera):
        kc.die("give one of --path and --camera")
    size = tuple(int(v) for v in a.size.lower().split("x")) if a.size else None
    report = {"blend": bpy.data.filepath}

    shot = {}
    if a.path:
        with open(a.path) as f:
            shot = json.load(f)
        psize = size or tuple(shot.get("size") or (scene.render.resolution_x, scene.render.resolution_y))
        cam = path_camera(scene, shot, psize)
        size = psize
        span = (cam["k3d_t_first"], cam["k3d_t_last"])
        if a.keep:
            bpy.ops.wm.save_mainfile()
    else:
        cam = bpy.data.objects.get(a.camera) or bpy.data.objects.get("cam." + a.camera)
        if cam is None or cam.type != "CAMERA":
            kc.die("no camera called %s; the scene has: %s" % (a.camera, ", ".join(o.name for o in bpy.data.objects if o.type == "CAMERA")))
        span = (cam["k3d_t_first"], cam["k3d_t_last"]) if cam.name.startswith("shot.") else None
        shot = {k: json.loads(cam["k3d_" + k]) for k in ("hide", "show", "turn_figures") if isinstance(cam.get("k3d_" + k), str)}
    kc.use_camera(scene, cam, size)

    fps = parse_fps(a.fps) if a.fps else kc.scene_fps(scene)
    if a.t:
        span = (a.t[0], a.t[-1])
    if a.times:
        times = list(a.times)
        n = len(times)
    else:
        if span is None:
            kc.die("--camera needs --t or --times")
        n = 1 if len(a.t or []) == 1 or span[1] <= span[0] else int(math.floor((span[1] - span[0]) * fps + 1e-6)) + 1
        times = [span[0] + i / fps for i in range(n)]

    for off, names in ((False, list(shot.get("show", [])) + a.show), (True, list(shot.get("hide", [])) + a.hide)):
        for name in names:
            hit = [s[name] for s in (bpy.data.objects, bpy.data.collections) if name in s]
            for x in hit:
                if off and getattr(x, "animation_data", None) and x.animation_data.action:      # shown only for part of the event: that would win
                    x.animation_data_clear()
                x.hide_render = off
            if not hit:
                print("k3d_render: warning: nothing called %s to %s" % (name, "hide" if off else "show"))
    apply_removals(report, not a.no_removals)
    built = scene.get("k3d_mix") or "linear"
    report["mix"] = mix = a.mix or built
    if built == "display" and mix == "linear":
        kc.die("this scene was built with --mix display; build it without that for Blender's own mixing")
    if mix == "display" and built != "display":
        report["mix_report"] = m = kc.display_mixing(scene)
        print("k3d_render: mixing in display values: %d splats, %d points, %d pictures converted" % (m["splats"], m["points"], m["pictures"]), flush=True)
        if m["not_converted"]:
            print("k3d_render: warning: not converted, will come out too dark: %s" % ", ".join(m["not_converted"][:12]), flush=True)

    report["engine"] = kc.setup_engine(scene, a.engine, a.device, a.samples, a.threads, a.denoise)
    scene.render.film_transparent = a.transparent
    scene.render.use_motion_blur = False
    scene.render.use_persistent_data = True
    img = scene.render.image_settings
    out = os.path.abspath(a.output)
    ext = os.path.splitext(out)[1].lower()
    video = ext in (".mp4", ".mkv", ".mov")
    still = ext in (".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff") and n == 1
    if video and a.times:
        kc.die("--times gives separate pictures; use --t T T2 for a video")
    if n > 1 and ext in (".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff"):
        kc.die("several frames need a folder or a video file as output, not %s" % ext)
    if video and shutil.which("ffmpeg") is None:
        kc.die("a video output needs ffmpeg on the PATH; give a folder for frames instead")
    fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".exr": "OPEN_EXR", ".tif": "TIFF", ".tiff": "TIFF"}.get(ext, "PNG") if still else "PNG"
    try:
        img.media_type = "IMAGE"                          # Blender 5: pictures and videos are set apart
    except Exception:
        pass
    img.file_format = fmt
    img.color_mode = "RGBA" if a.transparent and fmt in ("PNG", "OPEN_EXR", "TIFF") else "RGB"
    if fmt == "PNG":
        img.compression = 15
    frames_dir = out + ".frames" if video else (os.path.dirname(out) if still else out)
    os.makedirs(frames_dir, exist_ok=True)

    print("k3d_render: %d frame(s), %dx%d, %s" % (n, scene.render.resolution_x, scene.render.resolution_y, report["engine"]), flush=True)
    report.update({"camera": cam.name, "fps": fps, "size": [scene.render.resolution_x, scene.render.resolution_y], "frames": []})
    t_start = time.time()
    turn = figure_turns(float(shot["turn_figures"])) if shot.get("turn_figures") else None
    for i, t in enumerate(times):
        kc.go_to_time(scene, t)
        if turn:
            turn(t, kc.camera_state(scene, cam)["position"])
        fp = out if still else os.path.join(frames_dir, "%06d.png" % i)
        scene.render.filepath = fp
        bpy.ops.render.render(write_still=True)
        st = kc.camera_state(scene, cam)
        st.update({"t": t, "file": fp})
        report["frames"].append(st)
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == n:
            print("k3d_render: frame %d/%d  t=%.3f  %.1f s so far" % (i + 1, n, t, time.time() - t_start), flush=True)
    report["seconds"] = time.time() - t_start

    if video:
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-framerate", a.fps or ("%d/%d" % (round(fps * 1001), 1001) if abs(fps * 1001 - round(fps * 1001)) < 1e-6 and abs(fps - round(fps)) > 1e-6 else "%.6f" % fps),
               "-i", os.path.join(frames_dir, "%06d.png")]
        wav = None
        if a.sound:
            wav = out + ".wav"
            scene.frame_start = int(math.floor(kc.frame_of(scene, times[0])))
            scene.frame_end = int(math.ceil(kc.frame_of(scene, times[-1])))
            bpy.ops.sound.mixdown(filepath=wav, container="WAV", codec="PCM", format="S16")
            cmd += ["-i", wav, "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", "-threads", str(a.threads), out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            kc.die("ffmpeg failed: %s" % r.stderr.strip())
        shutil.rmtree(frames_dir, ignore_errors=True)
        if wav and os.path.isfile(wav):
            os.remove(wav)
        for fr in report["frames"]:
            fr["file"] = out
    with open((out if (still or video) else os.path.join(out, "shot")) + ".json", "w") as f:
        json.dump(report, f, indent=1)
    print("k3d_render: done, %d frame(s) in %.1f s -> %s" % (n, report["seconds"], out), flush=True)


if __name__ == "__main__":
    main()
