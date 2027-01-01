#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""k3d_compare - for each real camera in a scene, put Blender's picture beside the real frame.

  python3 blender/k3d_compare.py --blend SCENE.blend --event EVENT.json -o OUTDIR
  python3 blender/k3d_compare.py --blend SCENE.blend --images DIR -o OUTDIR
          [--t SECONDS] [--count N] [--width 640] [--media-map FROM=TO] [--suffix .mp4]
          [--samples 256] [--engine cycles] [--gpu] [--overlay] [--only NAME ...] [--keep-distortion]

Two sources for the real frame:
  --event EVENT.json  the recordings themselves. For every camera "cam.<name>" a time is picked (--t
                      when that camera was recording then, else the middle of its solved poses), and
                      ffmpeg takes the frame nearest to that moment from the recording the camera
                      wrote (the camera's "files" in cameras.json say which recordings are its own).
  --images DIR        the pictures the solve was made from, for cameras whose poses name their
                      picture (a COLMAP model, or "image" in cameras.json). --count N pictures per
                      camera, spread over its poses (default 1: the middle one).

The same moment is rendered through that camera with k3d_render.py. Written: OUTDIR/<name>.jpg (real
on the left, Blender on the right) and OUTDIR/compare.json with the difference in numbers.
Nothing is sent anywhere.

  --media-map FROM=TO  read recordings from another folder (for example small viewing copies):
                       a file path that starts with FROM is looked for under TO first
  --suffix S           added to the mapped file name (viewing copies called <original name>.mp4)
  --gpu                render on the GPU, through the GPU queue (k3d-gpu) when it is installed.
                       Without it everything is rendered on the CPU.
  --overlay            add a third picture with the two on top of each other (half and half; when the
                       room is only points, the points over the darkened real frame)

  --only NAME ...      only these cameras
  --mix display        render with half-clear splats mixed as splat trainers mix them (see
                       k3d_render.py); the right choice for a room of splats
  --keep-distortion    leave the real frame as it is. By default the lens distortion that the solve
                       gives for the camera is taken out of the real frame, because Blender's
                       picture has none (and a room is fitted to pictures treated the same way).

Runs outside Blender. Needs numpy and Pillow, and ffmpeg for --event.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, what):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or "k3d: ERROR" in r.stdout:
        sys.exit("k3d_compare: %s failed:\n%s" % (what, (r.stdout + r.stderr)[-2000:]))
    return r.stdout


def placed_files(ev):
    """Video files of an evsync JSON with their place on the event clock."""
    out = []
    for c in ev.get("cameras", []):
        sync = c.get("sync") or {}
        fit = c.get("in_recording") or sync
        if not c.get("video") or "offset" not in fit or (not sync.get("ok", True) and "in_recording" not in c):
            continue
        # the offset lines up the sound; the picture is shown a little later or earlier than its own sound when that was measured
        rate, off = fit.get("rate", 1.0), fit["offset"] + float((c.get("picture") or {}).get("offset") or 0.0)
        v0 = c.get("video_start") if c.get("video_start") is not None else (c.get("start") or 0.0)
        end = (c.get("start") or 0.0) + (c.get("duration") or 0.0)
        num, _, den = str(c["video"].get("avg_frame_rate") or "30").partition("/")
        fps = float(num) / float(den or 1) if float(num) > 0 and float(den or 1) > 0 else 30.0
        out.append({"file": c["file"], "name": os.path.basename(c["file"]), "rate": rate, "offset": off, "fps": fps, "start": float(c.get("start") or 0.0),
                    "t0": rate * v0 + off, "t1": rate * end + off})
    return out


def real_frame(path, t_cam, fps, width, out, start=0.0):
    """The frame nearest to file time t_cam (the file's own timestamps), scaled to `width`."""
    # -ss counts from the file's first timestamp (start); -copyts keeps the file's own times for the exact pick.
    # A later file of one long recording starts thousands of seconds in, and its decoding times cannot be trusted there.
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-fflags", "+igndts", "-ss", "%.6f" % max(t_cam - start - 1.0, 0.0),
           "-copyts", "-i", path, "-vf", "select='gte(t\\,%.6f)',scale=%d:-2" % (t_cam - 0.5 / fps, width),
           "-frames:v", "1", "-fps_mode", "passthrough", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and os.path.isfile(out), r.stderr.strip()


def jobs_from_event(cam, files, a, tmp):
    name = cam["name"][4:]
    mine = [f for f in files if f["name"] in cam["files"]] if cam["files"] else []
    if not mine:
        return [{"camera": name, "skipped": "the scene does not say which recordings this camera wrote"}]
    t_lo, t_hi = cam["t"] if cam["t"] else (min(f["t0"] for f in mine), max(f["t1"] for f in mine))
    t = a.t if a.t is not None and any(f["t0"] <= a.t <= f["t1"] for f in mine) else 0.5 * (t_lo + t_hi)
    f = next((f for f in mine if f["t0"] <= t <= f["t1"]), None)
    if f is None:                                   # the middle fell between two recordings
        f = min(mine, key=lambda f: abs(0.5 * (f["t0"] + f["t1"]) - t))
        t = 0.5 * (f["t0"] + f["t1"])
    path = f["file"]
    if a.media_map:
        src, _, dst = a.media_map.partition("=")
        if path.startswith(src) and os.path.isfile(dst + path[len(src):] + a.suffix):
            path = dst + path[len(src):] + a.suffix        # no copy there: the recording itself is read
    if not os.path.isfile(path):
        return [{"camera": name, "skipped": "recording not found: %s" % path}]
    t_cam = (t - f["offset"]) / f["rate"]
    real_png = os.path.join(tmp, name + "_real.png")
    ok, err = real_frame(path, t_cam, f["fps"], a.width, real_png, f["start"])
    if not ok:
        return [{"camera": name, "skipped": "no frame at %.3f s of %s: %s" % (t_cam, path, err[-300:])}]
    return [{"camera": name, "label": name, "t": t, "real": real_png, "source": f["name"], "file_time": t_cam}]


def jobs_from_images(cam, a):
    name = cam["name"][4:]
    have = []
    for n, t in cam.get("images") or []:                    # the same picture may be kept under another file type
        types = (".jpg", ".png", ".jpeg", ".JPG")
        tries = [n] + [os.path.splitext(n)[0] + e for e in types] + [os.path.splitext(os.path.basename(n))[0] + e for e in types]
        found = next((x for x in tries if os.path.isfile(os.path.join(a.images, x))), None)
        if found:
            have.append((found, t))
    if not have:
        return [{"camera": name, "skipped": "none of this camera's solved pictures is in %s" % a.images}]
    k = max(1, min(a.count, len(have)))
    pick = [have[int(round((i + 0.5) * len(have) / k - 0.5))] for i in range(k)]
    return [{"camera": name, "label": name if k == 1 else "%s_%d" % (name, i + 1), "t": t, "real": os.path.join(a.images, n), "source": n}
            for i, (n, t) in enumerate(pick)]


def without_distortion(A, fx, fy, cx, cy, dist):
    """The picture as a lens with no distortion would have taken it: same size, same lens centre and
    focal length (what cv2.undistort does with the same camera matrix). -> (picture, mask of filled pixels)"""
    h, w = A.shape[:2]
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x, y = (u - cx) / fx, (v - cy) / fy
    r2 = x * x + y * y
    k1, k2, k3, p1, p2 = (float(dist.get(k) or 0.0) for k in ("k1", "k2", "k3", "p1", "p2"))
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    su = fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx - 0.5      # where this pixel is in the real picture
    sv = fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy - 0.5
    x0, y0 = np.floor(su).astype(int), np.floor(sv).astype(int)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0, y0 = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
    a, b = (su - x0)[..., None], (sv - y0)[..., None]
    out = A[y0, x0] * (1 - a) * (1 - b) + A[y0, x0 + 1] * a * (1 - b) + A[y0 + 1, x0] * (1 - a) * b + A[y0 + 1, x0 + 1] * a * b
    out[~ok] = 0
    return out, ok


def main():
    ap = argparse.ArgumentParser(description="Blender's picture beside the real frame, per camera.")
    ap.add_argument("--blend", required=True); ap.add_argument("--event"); ap.add_argument("--images")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--t", type=float); ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--media-map"); ap.add_argument("--suffix", default="")
    ap.add_argument("--samples", type=int, default=256); ap.add_argument("--engine", default="cycles")
    ap.add_argument("--gpu", action="store_true"); ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--keep-distortion", action="store_true"); ap.add_argument("--only", nargs="+")
    ap.add_argument("--mix", choices=["linear", "display"])
    a = ap.parse_args()
    if not a.event and not a.images:
        sys.exit("k3d_compare: give --event or --images")
    from PIL import Image
    os.makedirs(a.output, exist_ok=True)
    tool = os.path.join(HERE, "k3d_blender.sh")
    gpu = next(([p] for p in (shutil.which("k3d-gpu"), "/opt/k3d/bin/k3d-gpu") if a.gpu and p and os.path.isfile(p)), [])
    tmp = tempfile.mkdtemp(prefix="k3d_compare_")
    run([tool, "export", "--blend", a.blend, "--list", "--report", tmp + "/list.json"], "listing the scene")
    ls = json.load(open(tmp + "/list.json"))
    files = placed_files(json.load(open(a.event))) if a.event else []
    jobs = []
    for cam in ls["cameras"]:
        if cam["kind"] == "real" and (not a.only or cam["name"][4:] in a.only):
            jobs += jobs_from_images(cam, a) if a.images else jobs_from_event(cam, files, a, tmp)
    results, mix_used = [], a.mix
    for j in jobs:
        if "skipped" in j:
            print("k3d_compare: %s skipped: %s" % (j["camera"], j["skipped"]), flush=True)
            results.append(j)
            continue
        real = Image.open(j["real"]).convert("RGB")
        if real.size[0] != a.width:
            real = real.resize((a.width, max(2, round(real.size[1] * a.width / real.size[0] / 2) * 2)), Image.LANCZOS)
        w, h = real.size
        label = re.sub(r"[^A-Za-z0-9_.-]", "_", j["label"])
        bl_png = os.path.join(tmp, label + "_blender.png")
        run(gpu + [tool, "render", "--blend", a.blend, "--camera", "cam." + j["camera"], "--t", "%.6f" % j["t"], "--size", "%dx%d" % (w, h),
                   "--engine", a.engine, "--device", "gpu" if a.gpu else "cpu", "--samples", str(a.samples)] + (["--mix", a.mix] if a.mix else []) + ["-o", bl_png],
            "rendering camera " + j["camera"])
        bl = Image.open(bl_png).convert("RGB")
        A, B = np.asarray(real, float), np.asarray(bl, float)
        rj = json.load(open(bl_png + ".json"))
        st, mix_used = rj["frames"][0], rj.get("mix")               # the exact camera of that picture
        dist = {} if a.keep_distortion else st.get("distortion") or {}
        ok = np.ones(A.shape[:2], bool)
        if dist:                                                    # Blender's lens has no distortion: take it out of the real frame
            s = w / float(st["width"])
            A, ok = without_distortion(A, st["fx"] * s, st["fy"] * s, st["cx"] * s, st["cy"] * s, dist)
            real = Image.fromarray(A.astype(np.uint8))
        mse = float(((A - B)[ok] ** 2).mean())
        panels = [real, bl]
        if a.overlay:                                   # third picture: the two on top of each other, to see how they line up
            dots = not ls.get("room") or ls["room"]["kind"] == "pointcloud"
            mix = np.clip(0.5 * A + B, 0, 255) if dots else 0.5 * A + 0.5 * B
            panels.append(Image.fromarray(mix.astype(np.uint8)))
        both = Image.new("RGB", (len(panels) * (w + 4) - 4, h), (255, 255, 255))
        for i, p in enumerate(panels):
            both.paste(p, (i * (w + 4), 0))
        out = os.path.join(a.output, label + ".jpg")
        both.save(out, quality=88)
        r = {"camera": j["camera"], "t": j["t"], "source": j["source"], "picture": out, "size": [w, h],
             "mean_abs_difference": float(np.abs(A - B)[ok].mean() / 255), "psnr_db": 10 * math.log10(255 ** 2 / mse) if mse else None,
             "real_mean": float(A[ok].mean() / 255), "blender_mean": float(B[ok].mean() / 255), "distortion_removed": dist}
        if "file_time" in j:
            r["file_time"] = j["file_time"]
        results.append(r)
        print("k3d_compare: %s at t=%.2f (%s): PSNR %.1f dB, mean difference %.3f -> %s"
              % (j["label"], j["t"], j["source"], r["psnr_db"] or 99, r["mean_abs_difference"], out), flush=True)
    with open(os.path.join(a.output, "compare.json"), "w") as fo:
        json.dump({"blend": a.blend, "mix": mix_used, "note": "Blender's picture has no lens distortion; where the solve gives the lens's distortion it was "
                   "taken out of the real frame (distortion_removed), unless --keep-distortion", "cameras": results}, fo, indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
