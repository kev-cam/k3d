#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""k3d_over - a camera move with the room drawn by the splat renderer and everything else by Blender.

  python3 blender/k3d_over.py --blend SCENE.blend --shot NAME --room MODEL.npz|ROOM.ply -o OUT.mp4
          [--size 1280x720] [--times T ...] [--audio FILE@SECONDS] [--hide NAME ...] [--samples 24] [--gpu]

Blender draws the display and the people of the scene along the move, with nothing behind them; evsplat.py draws
the room along the same move (the exact camera of every frame comes from Blender); the two are laid over each
other. The room is then the picture its splats were fitted to give, without render grain, and on the
processor this is many times faster than drawing the splats in Blender.

What it cannot do: nothing in the room hides a person or the display. Good where they stand in front of the
room, or where the person was cut out by a camera near the move (what hid them there is already cut away).
It does not see the scene's "remove" and "keep" boxes: write the cleaned room with k3d_export.py --room
first, and give that file as --room.

  --shot NAME     a move in the scene ("shot.NAME" or "NAME"), or --path SHOT.json
  --room          what evsplat.py render takes: a model.npz, a splat .ply, or the folder it is in.
                  It must be in the scene's solve space (the same room the scene was built with)
  --times T ...   single pictures at these event times instead of a video: OUT is then a folder
  --audio F@T     sound file and the event time of its first sample
  --hide          more things of the scene to leave out (the room and the reliefs always are)
  --python P      the Python that has numba, for evsplat.py (default: $K3D_PYTHON, /opt/k3d/venv/bin/python, this one)
  --jobs N        evsplat.py processes side by side, 8 threads each (default 2)
  --gpu           both renderers on the GPU, each through the GPU queue (k3d-gpu) when it is there

Plain Python: needs numpy, Pillow and ffmpeg.
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import k3d_common as kc


def over(layer, room):
    """Blender's picture (straight alpha) over the room's."""
    L, B = np.asarray(layer.convert("RGBA"), float), np.asarray(room.convert("RGB"), float)
    a = L[..., 3:] / 255.0
    return np.clip(L[..., :3] * a + B * (1 - a) + 0.5, 0, 255).astype(np.uint8)


def splat_cameras(frames, size):
    """Blender's exact cameras (k3d_render.py's JSON) -> evsplat.py's --cameras list"""
    out = []
    for i, f in enumerate(frames):
        R = kc.qvec_to_rotmat(f["q"])
        out.append({"name": "%06d" % i, "pos": f["position"], "dir": R[2].tolist(), "up": (-R[1]).tolist(), "size": list(size),
                    "focal_px": f["fx"] * size[0] / f["width"]})
    return out


def main():
    ap = argparse.ArgumentParser(description="A camera move: the room by the splat renderer, the rest by Blender.")
    ap.add_argument("--blend", required=True); ap.add_argument("--shot"); ap.add_argument("--path"); ap.add_argument("--room", required=True)
    ap.add_argument("-o", "--output", required=True); ap.add_argument("--size", default="1280x720"); ap.add_argument("--times", type=float, nargs="+")
    ap.add_argument("--audio"); ap.add_argument("--hide", nargs="*", default=[]); ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--python"); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    if bool(a.shot) == bool(a.path):
        sys.exit("k3d_over: give one of --shot and --path")
    from PIL import Image
    py = next(p for p in (a.python, os.environ.get("K3D_PYTHON"), "/opt/k3d/venv/bin/python", sys.executable) if p and os.path.isfile(p))
    queue = next(([p] for p in (shutil.which("k3d-gpu"), "/opt/k3d/bin/k3d-gpu") if a.gpu and p and os.path.isfile(p)), [])
    size = tuple(int(v) for v in a.size.lower().split("x"))
    tmp = tempfile.mkdtemp(prefix="k3d_over_")
    t0 = time.time()
    try:
        who = ["--path", a.path] if a.path else ["--camera", a.shot if a.shot.startswith(("shot.", "cam.")) else "shot." + a.shot]
        cmd = queue + [os.path.join(HERE, "k3d_blender.sh"), "render", "--blend", a.blend] + who + ["--size", a.size, "--samples", str(a.samples), "--transparent",
                       "--device", "gpu" if a.gpu else "cpu", "-o", tmp + "/layer"] + (["--times"] + ["%.6f" % t for t in a.times] if a.times else [])
        r = subprocess.run(cmd + ["--hide", "room", "Relief", "Sparse"] + a.hide, capture_output=True, text=True)
        if r.returncode or not os.path.isfile(tmp + "/layer/shot.json"):
            sys.exit("k3d_over: Blender failed:\n" + (r.stdout + r.stderr)[-1500:])
        sh = json.load(open(tmp + "/layer/shot.json"))
        fr = sh["frames"]
        t1 = time.time()
        cams = splat_cameras(fr, size)
        jobs = []
        n = max(1, 1 if a.gpu else min(a.jobs, len(cams)))
        for j in range(n):
            json.dump(cams[j::n], open("%s/cams%d.json" % (tmp, j), "w"))
            jobs.append(subprocess.Popen(queue + [py, os.path.join(os.path.dirname(HERE), "evsplat.py"), "render", a.room, "-o", tmp + "/room", "--cameras", "%s/cams%d.json" % (tmp, j)]
                                         + ([] if a.gpu else ["--cpu"]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "OMP_NUM_THREADS": "8"}))
        for p in jobs:
            said = p.communicate()[0]
            if p.returncode:
                sys.exit("k3d_over: evsplat.py failed:\n" + said[-1500:])
        t2 = time.time()
        out = os.path.abspath(a.output)
        dst = out if a.times else tmp + "/out"
        os.makedirs(dst, exist_ok=True)
        for i in range(len(fr)):
            Image.fromarray(over(Image.open("%s/layer/%06d.png" % (tmp, i)), Image.open("%s/room/%06d.png" % (tmp, i)))).save("%s/%06d.png" % (dst, i), compress_level=1)
        if not a.times:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            fps = sh["fps"]
            rate = "%d/1001" % round(fps * 1001) if abs(fps * 1001 - round(fps * 1001)) < 1e-6 else "%.6f" % fps
            cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-framerate", rate, "-i", dst + "/%06d.png"]
            if a.audio:
                f, _, at = a.audio.rpartition("@")
                start = fr[0]["t"] - float(at)
                cmd += (["-ss", "%.6f" % start] if start >= 0 else ["-itsoffset", "%.6f" % -start]) + ["-i", f, "-c:a", "aac", "-b:a", "192k", "-t", "%.6f" % (len(fr) / fps)]
            r = subprocess.run(cmd + ["-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", "-threads", "8", out], capture_output=True, text=True)
            if r.returncode:
                sys.exit("k3d_over: ffmpeg failed: " + r.stderr[-800:])
        sh.update({"room": a.room, "blend": a.blend, "how": "room by evsplat.py, the rest by Blender, laid over each other"})
        json.dump(sh, open(out + ("/shot.json" if a.times else ".json"), "w"), indent=1)
        print("k3d_over: %d frame(s) %dx%d -> %s (Blender %.0f s, room %.0f s, joining %.0f s)" % (len(fr), *size, out, t1 - t0, t2 - t1, time.time() - t2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
