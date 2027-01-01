#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""k3d_relief - a real picture on its own depth, for a camera move that stays near the real camera.

  python3 blender/k3d_relief.py --picture P.png --inverse-depth D.npy --cameras cameras.json --view ID
          -o OUT.npz [--name NAME] [--step 2] [--tear 0.05] [--display] [--distorted]

The picture is laid over a mesh whose points sit at the distance each part of the picture was taken
from. Seen from the camera's own place it is the picture itself, pixel for pixel; from a step to
the side, near things move against far ones as they should. What the camera never saw is not there: where
something near hid the background, the gap is filled by stretching the background's colour next to it
(a guess, good for plain walls, wrong for anything else). So it serves short moves near one real camera,
and is no replacement for a room seen from many places.

  --picture        the picture, lens distortion already taken out (--distorted: take it out here)
  --inverse-depth  .npy, 1 / distance along the camera's axis for each pixel of the undistorted picture, in
                   the solve's units, any size of the same shape (evsplat.py depths writes such files)
  --cameras        cameras.json as evcam.py export writes it; --view says which view took the picture
  --step           one mesh point every so many picture pixels (1920 wide)
  --tear           neighbouring points whose distances differ by more than this share are not one surface
  --display        put everything inside the outline of the display on the display's own plane

Writes OUT.npz (verts, faces, uv, name, picture) and OUT.png beside it. k3d_scene.py --relief reads it.
Plain Python: needs numpy, scipy and Pillow.
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k3d_compare


def sharpen_steps(d, tear, size=31, blur=3.0):
    """Depth estimates blur the step between a near thing and what is behind it: points half way, which belong to
    neither. Give each of them the nearer of the two sides. A little smoothing first makes the outline a smooth
    line instead of stairs. A slope (a floor, a table top) changes as much over the same width, but evenly: left alone."""
    from scipy import ndimage
    d = ndimage.gaussian_filter(d, blur)
    lo, hi = ndimage.minimum_filter(d, size), ndimage.maximum_filter(d, size)
    gy, gx = np.gradient(d)
    steep = ndimage.maximum_filter(np.hypot(gx, gy), size)
    step = (hi > lo * (1 + tear)) & (steep * size > 1.5 * (hi - lo))
    return np.where(step, np.where(d - lo < hi - d, lo, hi), d)


def outline(display, K, R, C, grow):
    """The display's corners in the picture, its outline grown by a share of its size."""
    q = (np.asarray(display, float) - C) @ R.T
    px = np.stack([K[0] * q[:, 0] / q[:, 2] + K[1], K[0] * q[:, 1] / q[:, 2] + K[2]], axis=1)
    return q, px.mean(0) + (px - px.mean(0)) * grow


def within(px, U, V):
    ok = np.ones(U.shape, bool)
    for i in range(4):
        a, b = px[i], px[(i + 1) % 4]
        ok &= ((b[0] - a[0]) * (V - a[1]) - (b[1] - a[1]) * (U - a[0])) >= 0
    return ok


def build(inv, K, R, C, size, tear=0.05, display=None, reach=14):
    """inv: inverse depth at the mesh's points (rows, columns). K = (f, cx, cy) in picture pixels.
    -> verts, faces, uv (v up). First the surfaces, then the fill behind each step."""
    w, h = size
    rows, cols = inv.shape
    u = np.linspace(0, w, cols)
    v = np.linspace(0, h, rows)
    U, V = np.meshgrid(u, v)
    rays = np.stack([(U - K[1]) / K[0], (V - K[2]) / K[0], np.ones_like(U)], axis=-1)
    z = 1.0 / np.maximum(inv, 1e-6)
    if display is not None:
        q, px = outline(display, K, R, C, 1.04)                             # its frame too
        n = np.cross(q[1] - q[0], q[3] - q[0])
        inside = within(px, U, V)
        z = np.where(inside, (n @ q[0]) / (rays @ n) * 1.004, z)            # just behind the lit panel
    X = (rays * z[..., None]) @ R + C                                       # rows of R are the camera's axes
    uv = np.stack([U / w, 1 - V / h], axis=-1)
    idx = np.arange(rows * cols).reshape(rows, cols)
    quad = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], axis=-1).reshape(-1, 4)
    zq = z.reshape(-1)[quad]
    torn = zq.max(1) > zq.min(1) * (1 + tear)
    verts, faces, uvs = [X.reshape(-1, 3)], [quad[~torn]], [uv.reshape(-1, 2)]
    if torn.any():                                                          # the gap: same corners, colour of the farthest one
        t = quad[torn]
        far = t[np.arange(len(t)), zq[torn].argmax(1)]
        # the farthest corner sits on the edge itself and is often stained by the near thing: take the colour a few steps further out
        r, c = np.divmod(far, cols)
        near = t[np.arange(len(t)), zq[torn].argmin(1)]
        rn, cn = np.divmod(near, cols)
        away = np.stack([r - rn, c - cn], axis=1).astype(float)             # from the near thing outwards
        away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
        m = reach * cols / w                                                # so many picture pixels, in mesh points
        r2, c2 = r.copy(), c.copy()
        for part in (0.33, 0.66, 1.0):
            r3 = np.clip(np.round(r + part * m * away[:, 0]), 0, rows - 1).astype(int)
            c3 = np.clip(np.round(c + part * m * away[:, 1]), 0, cols - 1).astype(int)
            ok = np.abs(z[r3, c3] / z[r, c] - 1) < 2 * tear
            r2, c2 = np.where(ok, r3, r2), np.where(ok, c3, c2)
        base = rows * cols
        verts.append(X.reshape(-1, 3)[t.reshape(-1)])
        uvs.append(np.repeat(uv[r2, c2], 4, axis=0))
        faces.append(base + np.arange(4 * len(t)).reshape(-1, 4))
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(uvs), float(torn.mean())


def main():
    ap = argparse.ArgumentParser(description="A real picture on its own depth, for k3d_scene.py --relief.")
    ap.add_argument("--picture", required=True); ap.add_argument("--inverse-depth", required=True)
    ap.add_argument("--cameras", required=True); ap.add_argument("--view", required=True)
    ap.add_argument("-o", "--output", required=True); ap.add_argument("--name")
    ap.add_argument("--step", type=int, default=2); ap.add_argument("--tear", type=float, default=0.05)
    ap.add_argument("--display", action="store_true"); ap.add_argument("--distorted", action="store_true")
    a = ap.parse_args()
    from PIL import Image
    from scipy import ndimage
    cj = json.load(open(a.cameras))
    view = next((v for r in cj["recordings"] for v in r["views"] if v["id"] == a.view and v.get("placed")), None)
    if view is None:
        sys.exit("k3d_relief: no placed view called %s in %s" % (a.view, a.cameras))
    im = Image.open(a.picture).convert("RGB")
    w, h = im.size
    # the solve's pictures are 1920 wide; a picture of another size has its lens scaled
    full = float(view.get("width") or cj.get("width") or 1920)
    f = float(view["f_px"]) * w / full
    K = (f, w / 2.0, h / 2.0)
    if a.distorted and view.get("k1"):
        A, _ = k3d_compare.without_distortion(np.asarray(im, float), f, f, K[1], K[2], {"k1": view["k1"]})
        im = Image.fromarray(np.clip(A + 0.5, 0, 255).astype(np.uint8))
    inv = np.load(a.inverse_depth).astype(np.float64)
    inv = ndimage.median_filter(inv, 3)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float64)                          # to the picture's own size first, smoothly:
    inv = ndimage.map_coordinates(inv, [(gy + 0.5) * inv.shape[0] / h - 0.5, (gx + 0.5) * inv.shape[1] / w - 0.5], order=1, mode="nearest")
    inv = sharpen_steps(inv, a.tear)
    rows, cols = h // a.step + 1, w // a.step + 1
    gy, gx = np.meshgrid(np.linspace(0, inv.shape[0] - 1, rows), np.linspace(0, inv.shape[1] - 1, cols), indexing="ij")
    g = ndimage.map_coordinates(inv, [np.round(gy), np.round(gx)], order=0, mode="nearest")      # no mixing across a step
    corners = (cj.get("display") or {}).get("corners") if a.display else None
    if a.display and not corners:
        sys.exit("k3d_relief: --display, but the cameras file has no display corners")
    R, C = np.array(view["R_room_to_camera"], float), np.array(view["position"], float)
    if corners:                                                             # the lit picture goes dark: the scene's own panel shows it
        px = outline(corners, K, R, C, 1.02)[1]
        A = np.array(im)
        A[within(px, *np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5))] = 8
        im = Image.fromarray(A)
    V, F, uv, torn = build(g, K, R, C, (w, h), a.tear, corners)
    out = a.output if a.output.endswith(".npz") else a.output + ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    png = out[:-4] + ".png"
    im.save(png)
    name = a.name or os.path.basename(out)[:-4]
    np.savez_compressed(out, verts=V.astype(np.float32), faces=F.astype(np.int32), uv=uv.astype(np.float32),
                        name=name, picture=os.path.basename(png), view=a.view)
    print("k3d_relief: %s: %d points, %d faces, %.1f%% of the faces cross a step in depth; nearest %.2f, farthest %.2f"
          % (out, len(V), len(F), 100 * torn, 1 / g.max(), 1 / g.min()))


if __name__ == "__main__":
    main()
