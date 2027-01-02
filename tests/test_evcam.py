#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test evcam.py on a synthetic room: known points seen by tripod cameras that pan and zoom.

Needs numpy and scipy only (no footage, no GPU, no OpenCV). Prints PASS/FAIL lines.

Tolerances, for a room of 8 x 6 x 3 m, 1920 x 1080 images, 0.3 pixel noise, 2% wrong matches:
station position 5 cm, view direction 0.2 degrees, focal length 1%, room points 3 cm (median).
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import evcam  # noqa: E402

W, H = 1920, 1080
FAILED = []


def check(name, ok, detail=""):
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)
    if not ok:
        FAILED.append(name)


def look(pan, tilt):
    """World-to-camera rotation for a level camera (world z up), pan and tilt in degrees."""
    p, t = math.radians(pan), math.radians(tilt)
    fwd = np.array([math.cos(t) * math.cos(p), math.cos(t) * math.sin(p), math.sin(t)])
    right = np.array([math.sin(p), -math.cos(p), 0.0])
    return np.stack([right, np.cross(fwd, right), fwd])


def make_scene(rng):
    n = 2600
    face = rng.integers(0, 6, n)
    u = rng.random((n, 3)) * [8, 6, 3]
    for i, (ax, val) in enumerate([(0, 0), (0, 8), (1, 0), (1, 6), (2, 0), (2, 3)]):
        u[face == i, ax] = val
    inner = rng.random((500, 3)) * [6, 5, 1.2] + [1, 0.5, 0]
    pts = np.concatenate([u, inner])
    stations = {"A": ([6.5, 1.5, 1.5], 170), "B": ([5.5, 4.8, 1.6], 200), "C": ([3.0, 0.8, 1.4], 150),
                "D": ([7.2, 3.2, 1.7], 180), "E": ([4.5, 3.0, 1.2], 175)}
    views = []
    for key, (pos, pan0) in stations.items():
        if key == "E":
            shots = [(pan0, 0.0, 1.0)]            # one view only: nothing to share
        else:
            shots = [(pan0 + d, rng.uniform(-4, 4), z) for d, z in
                     zip(np.linspace(-24, 24, 7), [1.0, 2.6, 1.3, 3.0, 1.1, 2.2, 1.5])]
        for pan, tilt, zoom in shots:
            views.append({"station": key, "width": W, "height": H, "C": np.array(pos, float),
                          "R": look(pan, tilt), "f": zoom * W})
    ov, ot, oxy = [], [], []
    for i, v in enumerate(views):
        xc = (pts - v["C"]) @ v["R"].T
        with np.errstate(all="ignore"):
            px = v["f"] * xc[:, :2] / xc[:, 2:3] + [W / 2, H / 2]
        vis = np.where((xc[:, 2] > 0.3) & (px[:, 0] > 0) & (px[:, 0] < W) & (px[:, 1] > 0) & (px[:, 1] < H))[0]
        if len(vis) > 450:
            vis = rng.choice(vis, 450, replace=False)
        xy = px[vis] + rng.normal(0, 0.3, (len(vis), 2))
        bad = rng.random(len(vis)) < 0.02
        xy[bad] += rng.uniform(-150, 150, (int(bad.sum()), 2))
        ov.append(np.full(len(vis), i))
        ot.append(vis)
        oxy.append(xy)
    return pts, views, np.concatenate(ov), np.concatenate(ot), np.concatenate(oxy)


def compare(sol, pts, views):
    """Errors of a solved model against the truth, after the best similarity fit on the points."""
    m = np.isfinite(sol.X[:, 0])
    s, R, t = evcam.similarity(sol.X[m], pts[:sol.T][m])
    for _ in range(2):
        e = np.linalg.norm(s * sol.X[m] @ R.T + t - pts[:sol.T][m], axis=1)
        keep = e < 3 * np.median(e) + 1e-6
        s, R, t = evcam.similarity(sol.X[m][keep], pts[:sol.T][m][keep])
    e = np.linalg.norm(s * sol.X[m] @ R.T + t - pts[:sol.T][m], axis=1)
    out = {"points": float(np.median(e)), "pos": {}, "dir": [], "foc": []}
    for i, v in enumerate(views):
        if not sol.vplaced[i]:
            out["dir"].append(np.nan)
            out["foc"].append(np.nan)
            continue
        c = s * R @ sol.C[sol.st[i]] + t
        out["pos"][i] = float(np.linalg.norm(c - v["C"]))
        Rv = sol.R[i] @ R.T
        ang = math.degrees(math.acos(min(1.0, (np.trace(Rv @ v["R"].T) - 1) / 2)))
        out["dir"].append(ang)
        out["foc"].append(abs(sol.f[i] / v["f"] - 1))
    return out


def test_five_point(rng):
    worst = 0.0
    for _ in range(20):
        R = evcam.rotmat(rng.normal(0, 0.4, 3))
        t = evcam.unit(rng.normal(0, 1, 3))
        X = rng.normal(0, 1, (5, 3)) + [0, 0, 5]
        ra, rb = evcam.unit(X), evcam.unit(X @ R.T + t)
        E0 = evcam.skew(t) @ R
        E0 /= np.linalg.norm(E0)
        Es = evcam.five_point(ra, rb)
        worst = max(worst, min([min(np.abs(E - E0).max(), np.abs(E + E0).max()) for E in Es] or [1.0]))
    check("five-point solver finds the true relative pose", worst < 1e-6, "worst difference %.1e" % worst)


def test_same_centre(rng):
    pts = rng.random((400, 3)) * [8, 6, 3]
    C = np.array([7.0, 3.0, 1.5])

    def shoot(C, pan, f):
        xc = (pts - C) @ look(pan, 0).T
        return f * xc[:, :2] / xc[:, 2:3], xc[:, 2] > 0.3
    a, va = shoot(C, 180, 1500)
    b, vb = shoot(C, 170, 2600)
    c, vc = shoot(C + [0, 1.0, 0], 170, 2600)
    n = rng.normal(0, 0.3, a.shape)
    s1 = evcam.same_centre(a[va & vb], (b + n)[va & vb], rng=rng)
    s2 = evcam.same_centre(a[va & vc], (c + n)[va & vc], rng=rng)
    check("pan and zoom from one position is seen as one position", s1 > 0.9, "share %.2f" % s1)
    check("a tripod moved by 1 m is seen as two positions", s2 < 0.6, "share %.2f" % s2)


def test_still_and_stack(rng):
    pos = np.r_[np.zeros(30), np.linspace(0, 40, 10), np.full(25, 40.0), np.full(20, 90.0)]

    def shift(i, j):
        if 60 <= j < 63:
            return None            # cannot tell for a few samples
        return abs(pos[i] - pos[j])
    spans = evcam.split_still(shift, len(pos), 0.75, 3)
    check("still periods are cut where the camera moves", spans[:2] == [(0, 30), (39, 59)] and spans[-1] == (65, 84),
          str(spans))
    base = rng.integers(20, 60, (60, 80, 3)).astype(np.uint8)
    frames = np.repeat(base[None], 15, axis=0).copy()
    frames = np.clip(frames + rng.normal(0, 2, frames.shape), 0, 255).astype(np.uint8)
    for i in range(15):
        frames[i, 20:35, 4 * i:4 * i + 12] = 230          # something bright moves across
    med, spread, clean = evcam.stack_images(frames)
    mask = evcam.change_mask(spread, grow=2)
    check("the median over time removes what moved", np.abs(med.astype(int) - base).max() <= 6,
          "largest difference %d" % np.abs(med.astype(int) - base).max())
    check("the mask marks where something moved and little else",
          (mask[22:33, 2:66] == 0).mean() > 0.95 and (mask[45:, :] == 255).mean() > 0.95,
          "band %.2f, elsewhere %.2f" % ((mask[22:33, 2:66] == 0).mean(), (mask[45:, :] == 255).mean()))


def test_solve(rng):
    pts, views, ov, ot, oxy = make_scene(rng)
    quiet = lambda *a: None  # noqa: E731
    t0 = time.time()
    sol = evcam.Solver(views, ov, ot, oxy, seed=1, log=quiet)
    ok = sol.run()
    st = sol.stats()
    check("all views and stations placed", ok and st["views"] == len(views) and st["stations"] == 5,
          "%d of %d views, %d of 5 stations, %d points, %.2f px, %.0f s" % (
              st["views"], len(views), st["stations"], st["points"], st["mean_error_px"] or -1, time.time() - t0))
    c = compare(sol, pts, views)
    pos = max(c["pos"].values())
    check("station positions within 5 cm", pos < 0.05, "worst %.1f cm" % (100 * pos))
    check("view directions within 0.2 degrees", np.nanmax(c["dir"]) < 0.2, "worst %.3f" % np.nanmax(c["dir"]))
    check("focal lengths within 1%", np.nanmax(c["foc"]) < 0.01, "worst %.2f%%" % (100 * np.nanmax(c["foc"])))
    check("room points within 3 cm (median)", c["points"] < 0.03, "%.1f cm" % (100 * c["points"]))
    one = all(np.ptp(sol.C[sol.st[[i for i, v in enumerate(views) if v["station"] == k]]], axis=0).max() == 0
              for k in "ABCD")
    check("views of one station share one position", one)

    # the same model with every view free to take its own position: zoomed-in views drift
    free = sol.split_views()
    for _ in range(2):
        free.bundle(max_nfev=60)
    cf = compare(free, pts, views)
    tele = [i for i, v in enumerate(views) if v["f"] > 2 * W]
    a = max(c["pos"][i] for i in tele)
    b = max(cf["pos"][i] for i in tele)
    check("sharing the position helps the zoomed-in views", a < b, "shared %.1f cm, free %.1f cm" % (100 * a, 100 * b))

    # a model of part of the room in its own frame and scale (as a structure-from-motion
    # program gives) is brought into the solve's frame on the room points they share
    sc, turn, shift = 2.7, evcam.rotmat(np.array([0.3, -0.8, 0.5])), np.array([4.0, -2.0, 7.0])
    part = [i for i, v in enumerate(views) if v["station"] in "CD"]
    other = {i: (sol.R[i] @ turn.T, sc * turn @ sol.C[sol.st[i]] + shift, sol.f[i], sol.k[i], 100) for i in part}
    j = evcam.join_model(sol, other, log=quiet)
    dpos = max(np.linalg.norm(j[i][1] - sol.C[sol.st[i]]) for i in part) if j else 9.0
    dang = max(np.degrees(np.linalg.norm(evcam.rotvec(j[i][0] @ sol.R[i].T))) for i in part) if j else 9.0
    check("a second model in its own frame is joined within 2 cm, 0.05 degrees", dpos < 0.02 and dang < 0.05,
          "%.1f cm, %.3f deg" % (100 * dpos, dang))

    # hold out two views of station B and all of station D, solve, then register them
    hold = np.array([(v["station"] == "B" and i % 3 == 0) or v["station"] == "D" for i, v in enumerate(views)])
    t0 = time.time()
    h = evcam.Solver(views, ov, ot, oxy, seed=2, log=quiet)
    okh = h.run(hold=hold)
    before = int(h.vplaced.sum())
    h.register(hold)
    ch = compare(h, pts, views)
    held = np.where(hold)[0]
    reg = [i for i in held if h.vplaced[i]]
    check("held-out views are registered afterwards", okh and before == len(views) - len(held) and len(reg) == len(held),
          "%d of %d, %.0f s" % (len(reg), len(held), time.time() - t0))
    if reg:
        pos = max(ch["pos"][i] for i in reg)
        ang = max(ch["dir"][i] for i in reg)
        foc = max(ch["foc"][i] for i in reg)
        check("held-out views land within 8 cm, 0.3 degrees, 2%", pos < 0.08 and ang < 0.3 and foc < 0.02,
              "%.1f cm, %.3f deg, %.2f%%" % (100 * pos, ang, 100 * foc))


def test_moved_things(rng):
    """Two evenings in one room: the furniture was moved between them, and it is matched across them all the same."""
    fixed = rng.random((700, 3)) * [8, 0.2, 3] + np.where(rng.random((700, 1)) < 0.5, 1, 0) * [0, 6, 0]
    things = rng.random((420, 3)) * [2.5, 1.5, 1.2] + [2.5, 3.0, 0]
    moved = things + [1.1, -0.7, 0.0]
    views, obs = [], []
    for ev in (0, 1):
        room = np.concatenate([fixed, moved if ev else things])
        for s in range(5):
            C, pan0 = np.array([1.0 + 1.4 * s + 0.3 * ev, 0.9 + 0.2 * (s % 2), 1.5]), 90.0
            for d in (-14, 0, 14):
                R = look(pan0 + d, rng.uniform(-6, 2))
                x = (room - C) @ R.T
                u = 1500 * x[:, :2] / x[:, 2:]
                see = np.where((x[:, 2] > 0.3) & (np.abs(u) < [W / 2, H / 2]).all(1) & (rng.random(len(x)) < 0.8))[0]
                obs.append((np.full(len(see), len(views)), see, u[see] + [W / 2, H / 2] + rng.normal(0, 0.4, (len(see), 2))))
                views.append({"station": "%d%d" % (ev, s), "width": W, "height": H, "event": "evening %d" % ev, "C": C, "R": R})
    ov, ot, oxy = (np.concatenate([o[k] for o in obs]) for k in range(3))
    sol = evcam.Solver(views, ov, ot, oxy, seed=5, log=lambda *a: None)
    first = [i for i, v in enumerate(views) if v["station"][1] in "024" or v["event"] == "evening 0"]
    poses = {i: (evcam.rotmat(np.radians(rng.normal(0, 0.2, 3))) @ views[i]["R"], views[i]["C"] + rng.normal(0, 0.02, 3), 1500 * (1 + rng.normal(0, 0.01))) for i in first}
    sol.run_from(poses, free_k=False)
    check("views of both evenings are placed", sol.vplaced.all(), "%d of %d" % (sol.vplaced.sum(), len(views)))
    sc, turn, shift = evcam.similarity(np.array([sol.C[sol.st[i]] for i in range(len(views))]), np.array([v["C"] for v in views]))
    put = lambda X: sc * X @ turn.T + shift  # noqa: E731
    off = max(np.linalg.norm(put(sol.C[sol.st[i]]) - v["C"]) for i, v in enumerate(views))
    check("and stand right", off < 0.03, "worst %.1f cm" % (100 * off))
    apart = sol.ot != sol.home
    f = np.array([apart[sol.home == k].any() for k in range(700)])
    check("what is fixed keeps the evenings together", f.mean() < 0.02, "%.1f%% of the fixed points split" % (100 * f.mean()))
    right = []
    for ev, room in ((0, things), (1, moved)):
        for k in range(420):
            q = np.where((sol.home == 700 + k) & (sol.event[sol.ov] == ev))[0]
            if len(q) > 2 and len(set(sol.st[sol.ov[q]])) > 1:
                X = sol.X[sol.ot[q[0]]]
                right.append(np.isfinite(X[0]) and np.linalg.norm(put(X) - room[k]) < 0.05)
    sol.triangulate()
    while sol.part_evenings():
        sol.triangulate()
    n = int(np.isfinite(sol.X[sol.home_T:, 0]).sum())
    check("nothing to split leaves the points alone", n > 100 and sol.part_evenings() == 0 and np.isfinite(sol.X[sol.home_T:, 0]).sum() == n, "%d points of single evenings" % n)
    check("what was moved has its own place on each evening", len(right) > 300 and np.mean(right) > 0.95, "%.1f%% of %d" % (100 * np.mean(right), len(right)))


def test_second_chance(rng):
    """A view that the rough model could not hold is offered to the finished one."""
    room = np.concatenate([rng.random((500, 3)) * [8, 0.2, 3] + [0, 7, 0], rng.random((300, 3)) * [7, 2.5, 1.5] + [0.5, 4, 0]])
    views, obs = [], []
    for s in range(8):
        C, R = np.array([0.5 + 0.9 * s, 0.5 + 0.4 * (s % 2), 1.5]), look(90 - 4 * (s - 3.5), rng.uniform(-4, 1))
        x = (room - C) @ R.T
        u = 1500 * x[:, :2] / x[:, 2:]
        see = np.where((x[:, 2] > 0.3) & (np.abs(u) < [W / 2, H / 2]).all(1))[0]
        obs.append((np.full(len(see), s), see, u[see] + [W / 2, H / 2] + rng.normal(0, 0.4, (len(see), 2))))
        views.append({"station": "t%d" % s, "width": W, "height": H, "C": C, "R": R})
    ov, ot, oxy = (np.concatenate([o[k] for o in obs]) for k in range(3))

    class Late(evcam.Solver):
        done = 0

        def finish(self, *a):
            self.done += 1
            return super().finish(*a)

        def place_views(self, least=15, share=0.25, views=None):
            views = np.arange(self.V) if views is None else views
            return super().place_views(least, share, views if self.done else [v for v in views if v != 6])
    sol = Late(views, ov, ot, oxy, seed=3, log=lambda *a: None)
    sol.run_from({i: (views[i]["R"], views[i]["C"], 1500.0) for i in range(4)}, free_k=False)
    check("a view refused at first is placed in the end", sol.vplaced.all() and sol.done == 2, "%d of 8, %d finishes" % (sol.vplaced.sum(), sol.done))


def test_export_again():
    """A second export into the same folder replaces the binary model too."""
    import shutil
    import struct
    import tempfile
    if not shutil.which("colmap"):
        print("skip  no colmap here: binary models are not written")
        return
    with tempfile.TemporaryDirectory() as d:
        count = []
        for n in (1, 3):
            with open(os.path.join(d, "cameras.txt"), "w") as fc, open(os.path.join(d, "images.txt"), "w") as fi:
                for i in range(1, n + 1):
                    fc.write("%d SIMPLE_RADIAL 640 480 500 320 240 0\n" % i)
                    fi.write("%d 1 0 0 0 0 0 %d %d p%d.jpg\n10 10 -1\n" % (i, i, i, i))
            open(os.path.join(d, "points3D.txt"), "w").close()
            evcam.binary_model(d)
            with open(os.path.join(d, "images.bin"), "rb") as fh:
                count.append(struct.unpack("<Q", fh.read(8))[0])
    check("a new export replaces the old binary model", count == [1, 3], str(count))


def test_long_tracks(rng):
    """Points that very many views see survive a few views that are wrong about them."""
    n_view, n_pt = 90, 200
    pts = rng.uniform([-2, -2, 6], [2, 2, 9], (n_pt, 3))
    views = [{"station": i, "width": W, "height": H} for i in range(n_view)]
    C = np.c_[rng.uniform(-3, 3, n_view), rng.uniform(-1, 1, n_view), rng.uniform(-1, 1, n_view)]
    ov, ot = (a.ravel() for a in np.meshgrid(np.arange(n_view), np.arange(n_pt), indexing="ij"))
    x = pts[ot] - C[ov]
    xy = 1500 * x[:, :2] / x[:, 2:] + rng.normal(0, 0.4, (len(ov), 2)) + [W / 2, H / 2]
    bad = rng.random(len(ov)) < 0.2
    xy[bad] += rng.uniform(15, 300, bad.sum())[:, None] * evcam.unit(rng.normal(size=(bad.sum(), 2)))
    sol = evcam.Solver(views, ov, ot, xy, log=lambda *a: None)
    sol.f[:], sol.vplaced[:], sol.C[sol.st] = 1500.0, True, C
    sol.triangulate(thr=3.0)
    have = np.isfinite(sol.X[:, 0])
    miss = np.linalg.norm(sol.X[have] - pts[have], axis=1)
    check("points seen by 90 views survive one wrong view in five", have.all(), "%d of %d points" % (have.sum(), n_pt))
    check("and are right", len(miss) and miss.max() < 0.02, "worst %.1f cm" % (100 * miss.max() if len(miss) else -1))
    check("the wrong views are dropped, the others kept", not sol.ok[bad].any() and sol.ok[~bad].mean() > 0.999)
    # two things in equal parts: no majority, so no point
    mixed = np.where(ot < 2)[0]
    ot2 = np.zeros(len(mixed), int)
    half = (ot[mixed] == 1) == (ov[mixed] % 2 == 0)
    sol = evcam.Solver(views, ov[mixed][half], ot2[half], (1500 * x[mixed, :2] / x[mixed, 2:] + [W / 2, H / 2])[half], log=lambda *a: None)
    sol.f[:], sol.vplaced[:], sol.C[sol.st] = 1500.0, True, C
    sol.triangulate(thr=3.0)
    agree = int(sol.ok.sum())
    check("a track that shows two things gives at most one of them", not np.isfinite(sol.X[0, 0]) or
          (min(np.linalg.norm(sol.X[0] - pts[k]) for k in (0, 1)) < 0.02 and agree <= 46), "%d views left" % agree)


def test_whole_start(rng):
    """A first model that put the tripods together by itself is taken whole; one that smeared them is not."""
    pts, views, ov, ot, oxy = make_scene(rng)
    quiet = lambda *a: None  # noqa: E731
    mdl = {}
    for i, v in enumerate(views):
        R = evcam.rotmat(np.radians(rng.normal(0, 0.15, 3))) @ v["R"]
        mdl[i] = (R, v["C"] + rng.normal(0, 0.01, 3), v["f"] * (1 + rng.normal(0, 0.005)), 0.0, 300)
    wrong = [i for i, v in enumerate(views) if v["station"] == "B"][2]
    missing = [i for i, v in enumerate(views) if v["station"] in "ACD"][::5]
    mdl[wrong] = (mdl[wrong][0], mdl[wrong][1] + [0.9, 0.4, 0.0], 1.3 * mdl[wrong][2], 0.0, 300)
    for i in missing:
        del mdl[i]
    sol = evcam.Solver(views, ov, ot, oxy, seed=3, log=quiet)
    start = evcam.tripods_agree(sol, mdl, log=quiet)
    check("a first model with its tripods in place is taken, without the view it has wrong",
          start is not None and set(start) == set(mdl) - {wrong}, "%d views" % len(start or {}))
    t0 = time.time()
    evcam.solve_from(sol, [mdl], log=quiet)
    c, st = compare(sol, pts, views), sol.stats()
    check("the solve from it places every view", st["views"] == len(views), "%d of %d, %.0f s" % (st["views"], len(views), time.time() - t0))
    check("and is as good as from nothing", max(c["pos"].values()) < 0.05 and np.nanmax(c["dir"]) < 0.2 and np.nanmax(c["foc"]) < 0.01,
          "%.1f cm, %.3f deg, %.2f%%" % (100 * max(c["pos"].values()), np.nanmax(c["dir"]), 100 * np.nanmax(c["foc"])))
    # the usual fault with narrow views: each one somewhere else along its line of sight, with the zoom to match
    smeared = {i: (x[0], x[1] + rng.uniform(-1.5, 1.5) * x[0][2], x[2] * rng.uniform(0.7, 1.4), 0.0, 300) for i, x in mdl.items()}
    check("a first model with smeared tripods is not taken", evcam.tripods_agree(sol, smeared, log=quiet) is None)
    few = {i: mdl[i] for i in list(mdl)[:10]}
    check("nor is one of a small part of the views", evcam.tripods_agree(sol, few, log=quiet) is None)


def test_display(rng):
    """Solve from a wall display of known shape: tripod views and single frames, lenses that bend lines."""
    pts, views, ov, ot, oxy = make_scene(rng)
    quiet = lambda *a: None  # noqa: E731
    aspect, high = 16 / 9, 1.1
    grid = evcam.page_grid(aspect)
    lean = math.radians(6)                     # the display hangs on the wall x = 0 and leans into the room
    corner, across, down = np.array([0.12, 1.6, 2.4]), np.array([0, 1.0, 0]), np.array([-math.sin(lean), 0, -math.cos(lean)])
    disp = corner + high * (grid[:, :1] * across + grid[:, 1:] * down)
    # twelve more single frames of a hand-held camera; the first four see the display, others only the room
    hand = [([5.0, 2.2, 1.5], 178, 1.0), ([6.0, 3.6, 1.6], 188, 1.4), ([4.2, 1.2, 1.4], 160, 0.9), ([6.8, 2.5, 1.5], 180, 2.0)]
    hand += [([4.0 + 0.3 * i, 3.0 + 0.5 * (i % 3), 1.5], 196 + 11 * i, 0.95) for i in range(8)]
    for i, (pos, pan, zoom) in enumerate(hand):
        views.append({"station": "hand%d" % i, "width": W, "height": H, "C": np.array(pos, float), "R": look(pan, -4),
                      "f": zoom * W, "camera": "hand"})
    for v in views:
        v["k"] = -0.08 * (v["f"] / W) ** 2 if v.get("camera") else 0.02 * (v["f"] / W) ** 2

    def shoot(v, P, noise):
        xc = (P - v["C"]) @ v["R"].T
        u = xc[:, :2] / np.maximum(1e-6, xc[:, 2:3])
        px = v["f"] * (1 + v["k"] * (u ** 2).sum(1, keepdims=True)) * u + [W / 2, H / 2]
        ok = (xc[:, 2] > 0.3) & (np.abs(u * v["f"]) < [0.6 * W, 0.6 * H]).all(1) & (px > 0).all(1) & (px < [W, H]).all(1)
        return np.where(ok)[0], px[ok] + rng.normal(0, noise, (int(ok.sum()), 2))
    ov, ot, oxy, poses = [], [], [], {}
    base = len(pts)
    for i, v in enumerate(views):
        vis, xy = shoot(v, pts, 0.4)
        if len(vis) > 400:
            m = rng.choice(len(vis), 400, replace=False)
            vis, xy = vis[m], xy[m]
        bad = rng.random(len(vis)) < 0.03
        xy[bad] += rng.uniform(-150, 150, (int(bad.sum()), 2))
        g, gxy = shoot(v, disp, 0.3)
        if len(g) >= 12 and i % 3 != 1:        # the page is recognised in some of the views only
            pose = evcam.pose_from_plane(grid[g], gxy - [W / 2, H / 2], W)
            if pose[3] < 2.5 and pose[1][2] < 0:
                poses[i] = pose
                vis, xy = np.r_[vis, base + g], np.r_[xy, gxy]
        ov.append(np.full(len(vis), i))
        ot.append(vis)
        oxy.append(xy)
    t0 = time.time()
    sol = evcam.Solver(views, np.concatenate(ov), np.concatenate(ot), np.concatenate(oxy), seed=3, log=quiet)
    evcam.start_display(sol, (base, aspect, poses), log=quiet)
    sol.bundle(free_k=True, max_nfev=60, quota=1000)
    sol.triangulate(thr=3.0)
    sol.pin()
    st = sol.stats()
    if st["views"] < len(views):
        print("      not placed: %s" % [(views[i]["station"], len(sol.by_view[i])) for i in np.where(~sol.vplaced)[0]])
    some = np.bincount(sol.ov, minlength=len(views)) >= 60
    check("from the display: every view that sees 60 points or more is placed", sol.vplaced[some].all() and some.sum() > 35,
          "%d of %d views, started from %d that saw it, %.2f px, %.0f s" % (st["views"], len(views), len(poses), st["mean_error_px"],
                                                                            time.time() - t0))
    # true places in the display's own frame: no fit to the truth, the display alone ties the two together
    Q = np.stack([across, down, np.cross(across, down)])
    pos = [high * np.linalg.norm(sol.C[sol.st[i]] - Q @ (v["C"] - corner) / high) for i, v in enumerate(views) if sol.vplaced[i]]
    foc = [abs(sol.f[i] / v["f"] - 1) for i, v in enumerate(views) if sol.vplaced[i]]
    check("from the display: positions within 8 cm, focal lengths within 1%, size set by the display alone",
          max(pos) < 0.08 and max(foc) < 0.01, "worst %.1f cm, %.2f%%" % (100 * max(pos), 100 * max(foc)))
    sh = evcam.display_shape(sol, (base, aspect))
    check("the display comes out flat and 16:9", abs(sh["aspect_found"] / aspect - 1) < 0.005 and sh["flat_within"] < 0.01,
          "%.4f : 1, flat within %.2f%%" % (sh["aspect_found"], 100 * sh["flat_within"]))
    X = np.where(np.isfinite(sol.X[:base]), sol.X[:base], np.nan)
    X = X[np.isfinite(X[:, 0])]
    up, _ = evcam.find_up(X, np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), 1.0)
    off = math.degrees(math.acos(min(1.0, up @ (Q @ np.array([0, 0, 1.0])))))
    check("up is found from floor and ceiling although the display leans by 6 degrees", off < 0.3, "%.2f degrees off" % off)

    # a second camera is added to the finished solve, which must not move
    more = [i for i, v in enumerate(views) if v["station"] == "B"]
    known = {i: (sol.R[i].copy(), sol.C[sol.st[i]].copy(), sol.f[i]) for i in range(len(views)) if sol.vplaced[i] and i not in more}
    two = evcam.Solver(views, np.concatenate(ov), np.concatenate(ot), np.concatenate(oxy), seed=4, log=quiet)
    two.k[:] = np.where(np.isin(np.arange(len(views)), more), 0, sol.k)
    evcam.add_to(two, known, {}, log=quiet)
    gone = max(np.linalg.norm(two.C[two.st[i]] - q[1]) for i, q in known.items())
    b = int(sol.st[more[0]])
    off = high * np.linalg.norm(two.C[b] - sol.C[b]) if two.vplaced[more].all() else 9.0
    check("a camera is added to a finished solve without moving it", gone == 0 and off < 0.03,
          "%d of %d views, %.1f cm from where the whole solve had it" % (two.vplaced[more].sum(), len(more), 100 * off))

    # a frame whose matches are all wrong must not be let in with the camera
    i = more[0]
    bad = [np.array(o) for o in oxy]
    for n in range(len(views)):
        if n == i:
            bad[n] = rng.uniform([0, 0], [W, H], bad[n].shape)
    three = evcam.Solver(views, np.concatenate(ov), np.concatenate(ot), np.concatenate(bad), seed=4, log=quiet)
    three.k[:] = two.k
    evcam.add_to(three, known, {}, log=quiet)
    off = high * np.linalg.norm(three.C[b] - sol.C[b]) if three.vplaced[more[1:]].all() else 9.0
    check("a frame with wrong matches is not added", not three.vplaced[i] and off < 0.03,
          "%d of the %d others, %.1f cm" % (three.vplaced[more[1:]].sum(), len(more) - 1, 100 * off))

    # a view zoomed in on 0.3 m of a flat wall could be from anywhere along a line: that must be noticed
    flat = np.c_[np.zeros(200), rng.uniform(2.85, 3.15, 200), rng.uniform(1.4, 1.6, 200)]
    deep = flat + np.c_[rng.uniform(0, 2.5, 200), np.zeros((200, 2))]
    loose = []
    for P in (flat, deep):
        v = {"station": 0, "width": W, "height": H, "C": np.array([7.0, 3.0, 1.5]), "R": look(180, 0), "f": 12.0 * W, "k": 0.0}
        vis, xy = shoot(v, P, 0.5)
        one = evcam.Solver([v], np.zeros(len(vis), int), vis, xy, log=quiet)
        one.X[vis], one.R[0], one.f[0], one.C[0] = P[vis], v["R"], v["f"], v["C"]
        loose.append(one.looseness(0))
    check("a view whose distance is not fixed by its points is noticed", loose[0] > 0.06 > loose[1],
          "flat wall %.3f, things at many depths %.3f" % tuple(loose))


def test_places(rng):
    """Two solves that share views are laid over each other; a crowd in one place counts as one place."""
    turn, size, shift = evcam.rotmat(rng.normal(0, 0.6, 3)), 1.7, np.array([3.0, -2.0, 0.5])
    first = {i: (evcam.rotmat(rng.normal(0, 0.5, 3)), rng.random(3) * [8, 6, 1], 2000.0) for i in range(14)}
    second = {i: (R @ turn.T, size * turn @ C + shift, f) for i, (R, C, f) in first.items() if i >= 6}
    got = evcam.lay_over({i: first[i] for i in range(10)}, second, log=lambda *a: None)
    off = max(np.linalg.norm(got[i][1] - first[i][1]) for i in range(10, 14)) if got else 9.0
    check("a second solve is laid over the first through the views both have", sorted(got) == [10, 11, 12, 13] and off < 1e-6,
          "off by %.1e" % off)
    bad = {i: (R, rng.random(3) * 9, f) for i, (R, C, f) in second.items()}
    check("a second solve that disagrees is left out", evcam.lay_over({i: first[i] for i in range(10)}, bad, log=lambda *a: None) == {})

    pts = rng.random((60, 3)) * [1, 5, 2]
    C = np.r_[np.array([6.0, 2.0, 1.5]) + rng.normal(0, 0.03, (20, 3)), [[6.0, 4.5, 1.5]], [[7.5, 1.0, 1.4]]]
    views = [{"station": i, "width": W, "height": H} for i in range(len(C))]
    ov, ot = np.repeat(np.arange(len(C)), 60), np.tile(np.arange(60), len(C))
    sol = evcam.Solver(views, ov, ot, np.zeros((len(ov), 2)), log=lambda *a: None)
    sol.X, sol.C, sol.vplaced = pts, C, np.ones(len(C), bool)
    pl = sol.places()
    check("twenty frames from one standing place are one place", len(set(pl[:20])) == 1 and len(set(pl)) == 3, str(sorted(set(pl))))


def test_coverage():
    """Which squares of the floor plan are looked at from how many places."""
    at = np.array([[4.0, 0.0, 1.0], [4.1, 0.1, 1.0], [-4.0, 0.0, 1.0]])
    place = evcam.group_places(at, 0.5)
    views = [(look(180, 0), at[0], float(W), W, H), (look(180, 0), at[1], float(W), W, H), (look(180, 0), at[2], float(W), W, H)]
    n = evcam.floor_coverage(views, place, 1.0, np.arange(-7.0, 8.0), np.arange(-0.5, 1.0))
    check("the floor plan counts places, not frames", n.ravel().tolist() == [2] * 2 + [2] + [1] * 8 + [0] * 3, str(n.ravel().tolist()))


def test_behind(rng):
    """Two wrong matches with points behind a view must not ruin its focal length."""
    X = np.c_[rng.uniform(0, 3, 120), rng.uniform(1, 5, 120), rng.uniform(0, 2.5, 120)]
    X[:2, 0] = [9.0, 9.5]                                   # behind a camera at x = 7 that looks towards x = 0
    C, R = np.array([7.0, 3.0, 1.5]), look(180, 0)
    xc = (X - C) @ R.T
    xy = 1.5 * W * xc[:, :2] / np.abs(xc[:, 2:3]) + [W / 2, H / 2] + rng.normal(0, 0.5, (120, 2))
    sol = evcam.Solver([{"station": 0, "width": W, "height": H}], np.zeros(120, int), np.arange(120), xy, log=lambda *a: None)
    sol.X = X
    n = sol.place_views(20, 0.35)
    f = sol.f[0] / (1.5 * W) if n else 0.0
    check("points behind a new view do not ruin its focal length", abs(f - 1) < 0.01, "%.4f of the true one" % f)


def test_wild(rng):
    """Wrong matches to points close to the camera's own plane are thousands of pixels off: they must not pull a good pose away."""
    wall = np.c_[np.zeros(60), rng.uniform(1.5, 3.5, 60), rng.uniform(1, 2, 60)]          # a flat display fills most of the picture
    room = np.c_[rng.uniform(0.2, 2.5, 30), rng.uniform(1.6, 3.6, 30), rng.uniform(0.6, 2, 30)]
    near = np.c_[rng.uniform(6.6, 6.95, 12), rng.uniform(0, 6, 12), rng.uniform(0, 2.5, 12)]
    X, C, R = np.r_[wall, room, near], np.array([7.0, 2.5, 1.5]), look(180, 0)
    xc = (X - C) @ R.T
    xy = 2.5 * W * xc[:, :2] / xc[:, 2:] + [W / 2, H / 2] + rng.normal(0, 0.7, (len(X), 2))
    xy[90:] = rng.uniform([0, 0], [W, H], (12, 2))                                        # the wrong matches
    sol = evcam.Solver([{"station": 0, "width": W, "height": H}], np.zeros(len(X), int), np.arange(len(X)), xy, log=lambda *a: None)
    sol.X = X
    n = sol.place_views(20, 0.35)
    off = np.linalg.norm(sol.C[0] - C) if n else 9.0
    check("wild matches do not pull a new view away from where it was found", off < 0.15, "%.2f m off at 7 m, focal length %.3f of the true one" % (
        off, sol.f[0] / (2.5 * W)))


def test_noted_focal(rng):
    """Photographs: the focal length that the camera wrote down keeps a view of a flat wall at its distance."""
    X = np.c_[np.zeros(120), rng.uniform(1.0, 4.0, 120), rng.uniform(0.5, 2.5, 120)] + rng.normal(0, 0.004, (120, 3))
    C, R, f = np.array([7.0, 2.5, 1.5]), look(180, 0), 2.5 * W
    xc = (X - C) @ R.T
    xy = f * xc[:, :2] / xc[:, 2:] + [W / 2, H / 2] + rng.normal(0, 1.0, (120, 2))
    far = {}
    for name, note in (("none", None), ("noted", 1.03 * f)):
        sol = evcam.Solver([{"station": 0, "width": W, "height": H, "focal": note}], np.zeros(120, int), np.arange(120), xy, log=lambda *a: None)
        sol.X = X.copy()
        far[name] = np.linalg.norm(sol.C[0] - C) if sol.place_views(20, 0.35) else 99.0
    check("a noted focal length keeps a view of a flat wall at its distance", far["noted"] < 0.35 and far["noted"] < 0.5 * far["none"],
          "%.2f m off at 7 m with a note that is 3%% wrong, %.2f m without one" % (far["noted"], far["none"]))

    # a first model in which one view ran off: a thousand times the zoom from a thousand times as far
    pts, views, ov, ot, oxy = make_scene(rng)
    pick = [i for i in range(len(views)) if i % 2 == 0]
    keep = np.isin(ov, pick)
    vs = [dict(views[i], station=i, focal=views[i]["f"] * math.exp(rng.normal(0, 0.03))) for i in pick]
    sol = evcam.Solver(vs, np.searchsorted(pick, ov[keep]), ot[keep], oxy[keep], log=lambda *a: None)
    mdl = {i: (v["R"], v["C"], v["f"], 0.0, 300) for i, v in enumerate(vs)}
    run = next(i for i, v in enumerate(vs) if 1.5 < v["f"] / W < 3.5)
    mdl[run] = (vs[run]["R"], vs[run]["C"] - 7000 * vs[run]["R"][2], 1000 * vs[run]["f"], 0.0, 300)
    evcam.solve_from(sol, [mdl], log=lambda *a: None)
    c = compare(sol, pts, vs)
    check("a view that ran off in the first model is taken out and put back", sol.vplaced[run] and c["pos"][run] < 0.40 and c["foc"][run] < 0.06,
          "%.1f cm, focal length %.2f%% off" % (100 * c["pos"].get(run, 99), 100 * c["foc"][run]))
    # most views are fixed by the pictures; one that is not may end as far off as its note, and no further
    wrong = max(abs(v["focal"] / v["f"] - 1) for v in vs)
    check("notes that are 3% wrong do not spoil what the pictures know better", sol.vplaced.all() and np.median(c["foc"]) < 0.003
          and np.median(list(c["pos"].values())) < 0.02 and np.max(c["foc"]) < wrong + 0.01,
          "focal lengths %.2f%% off in the middle, %.2f%% at worst (the worst note: %.1f%%); positions %.1f cm in the middle" % (
              100 * np.median(c["foc"]), 100 * np.max(c["foc"]), 100 * wrong, 100 * np.median(list(c["pos"].values()))))


def test_take(rng):
    """Frames of one take by hand: a zoomed-in frame that a solve puts metres away is noticed and put back."""
    true = np.array([6.0, 2.0, 1.5]) + np.cumsum(rng.normal(0, 0.05, (8, 3)), axis=0)
    zoom = np.array([1, 1, 1, 4, 1, 1, 3, 1]) * float(W)
    views = [{"station": i, "width": W, "height": H, "take": "one", "time": 10.0 * i} for i in range(8)]
    views.append({"station": 8, "width": W, "height": H})          # another camera, far away: none of this take's business
    flat = np.c_[rng.normal(0, 0.05, 200), rng.uniform(1.4, 2.6, 200), rng.uniform(1.1, 1.9, 200)]
    sol = evcam.Solver(views, np.repeat(np.arange(9), 200), np.tile(np.arange(200), 9), np.zeros((1800, 2)), log=lambda *a: None)
    sol.X = flat
    for i in range(8):
        R = look(180, 0)
        xc = (flat - true[i]) @ R.T
        sol.xy[sol.by_view[i]] = zoom[i] * xc[:, :2] / xc[:, 2:3] + rng.normal(0, 0.5, (200, 2))
        sol.R[i], sol.f[i], sol.C[i], sol.vplaced[i] = R, zoom[i], true[i], True
    sol.R[8], sol.f[8], sol.C[8], sol.vplaced[8] = look(90, 0), float(W), np.array([1.0, -9.0, 1.5]), True
    sol.level = (np.array([0, 0, 1.0]), 1.5, 0.35)
    # twice as far with twice the zoom fits a flat wall nearly as well
    sol.C[3], sol.f[3] = true[3] + [6.0, 0, 0], 2 * zoom[3]
    n = sol.drop_jumps()
    check("the frame that jumps out of its take is found, no other", n == 1 and list(np.where(~sol.vplaced)[0]) == [3],
          "%d taken out" % n)
    sol.ot = np.where(sol.ov == 8, -1, sol.ot)
    sol.place_views(20, 0.35, views=[3])
    off = np.linalg.norm(sol.C[3] - true[3]) if sol.vplaced[3] else 9.0
    check("it is put back where its neighbours say", off < 0.3 and abs(sol.f[3] / zoom[3] - 1) < 0.05,
          "%.0f cm, focal length %.1f%%" % (100 * off, 100 * abs(sol.f[3] / zoom[3] - 1)))


def test_page(rng):
    """The page found in a picture: a right homography is kept, matches from one corner only are not."""
    aspect = 16 / 9
    R, C, f = look(8, -3), np.array([-4.0, 0.3, 1.1]), 1.5 * W
    place = lambda p: np.c_[np.zeros(len(p)), 0.9 - p[:, 0], 1.6 - p[:, 1]]  # noqa: E731

    def shoot(p):
        xc = (place(p) - C) @ R.T
        return f * xc[:, :2] / xc[:, 2:3] + [W / 2, H / 2]
    p = rng.random((300, 2)) * [aspect, 1]
    q = shoot(p) + rng.normal(0, 0.5, (300, 2))
    q[:150] = rng.random((150, 2)) * [W, H]    # half of the matches are wrong
    r = evcam.place_page(p, q, W, H, aspect)
    want = shoot(np.array([[0, 0], [aspect, 0], [aspect, 1], [0, 1.0]]))
    off = np.abs(np.array(r["quad"]) - want).max() if r else 99.0
    check("the page is found among as many wrong matches", off < 1.5, "corners within %.2f px" % off)
    o = evcam.outline_view(np.stack([want + rng.normal(0, 0.5, (4, 2)) for _ in range(5)]), W, H, aspect)
    pose = evcam.display_pose(o, {"width": W, "height": H}, aspect) if o else None
    true = np.array([0.9 - C[1], 1.6 - C[2], C[0]])           # in the display's frame: along, down, into the wall
    off = np.linalg.norm(pose[1] - true) if pose else 9.0
    # half a pixel of error at the corners means about 20 cm at this distance: a place to start from, no more
    check("without a deck the outline's four corners place the camera roughly", off < 0.3, "%.0f cm at 4 m" % (100 * off))
    per = [{"id": "p", "file": "a.mts", "t0": 10.0, "t1": 20.0}]
    c = {"t_own": list(range(30)), "sure": "0" * 12 + "1" * 6 + "0" * 12,
         "quad": [(want - 0.5 + (0 if 12 <= i < 18 else 50)).tolist() for i in range(30)]}
    o = evcam.outline_views(per, {"files": [{"file": "a.mts"}], "corners": c})
    check("corners are taken only where the slide file is sure of them", np.abs(np.array(o["p"]) - want).max() < 1e-6, "%d moments" % len(o["p"]))
    check("outlines that do not agree are refused",
          evcam.outline_view(np.stack([want + 20 * i for i in range(5)]), W, H, aspect) is None)
    few = p * 0.2
    check("matches from one corner of the page only are refused", evcam.place_page(few, shoot(few), W, H, aspect) is None)


def test_tracks(rng):
    """A few wrong matches must not cost the long chains, and must not mix things up."""
    views, things = 40, 300
    seen = rng.random((views, things)) < 0.7
    number = np.full((views, things), -1)
    number[seen] = np.arange(seen.sum())
    view, thing = np.where(seen)
    ea, eb, w = [], [], []
    for a in range(views):
        for b in range(a + 1, views):
            both = np.where(seen[a] & seen[b])[0]
            both = both[rng.random(len(both)) < 0.5]
            x, y = number[a, both], number[b, both].copy()
            wrong = rng.random(len(both)) < 0.02
            y[wrong] = rng.choice(number[b][seen[b]], wrong.sum())
            ea, eb, w = ea + [x], eb + [y], w + [np.full(len(both), len(both))]
    node, track, split = evcam.make_tracks(np.concatenate(ea), np.concatenate(eb), np.concatenate(w), view)
    check("chains with a wrong match are kept", split >= 1 and len(node) > 0.95 * seen.sum(), "%d of %d features, %d chains split" % (len(node), seen.sum(), split))
    check("no chain holds two features of one image", len(np.unique(np.c_[track, view[node]], axis=0)) == len(node))
    main_thing = np.array([np.bincount(thing[node][track == t]).argmax() for t in range(track.max() + 1)])
    right = float((main_thing[track] == thing[node]).mean())
    check("a chain shows one thing", right > 0.99, "%.1f%% of the features in the right chain" % (100 * right))
    longest = np.bincount(track).max()
    check("the long chains stay long", np.median(np.bincount(track)[track]) > 0.6 * 0.7 * views, "longest %d, half of the features in chains of %d or more" % (longest, np.median(np.bincount(track)[track])))
    e = [np.array([0, 1, 3]), np.array([1, 2, 4])]
    node, track, split = evcam.make_tracks(*e, np.ones(3), np.array([0, 1, 2, 0, 1]))
    check("chains without a contradiction are left as they are", split == 0 and node.tolist() == [0, 1, 2, 3, 4] and track.tolist() == [0, 0, 0, 1, 1])


def test_scan_by_keys():
    """Files with an index are scanned by their key frames: same pictures at the same times, same still periods."""
    import shutil
    import subprocess
    import tempfile
    try:
        import cv2
    except ImportError:
        print("SKIP  scan by key frames: this Python has no OpenCV")
        return
    if not shutil.which("ffmpeg"):
        print("SKIP  scan by key frames: no ffmpeg")
        return
    rng = np.random.default_rng(5)
    wall = cv2.resize(rng.integers(30, 220, (50, 120), np.uint8), (1200, 500), interpolation=cv2.INTER_CUBIC)
    for _ in range(150):
        x, y = int(rng.integers(0, 1150)), int(rng.integers(0, 470))
        cv2.rectangle(wall, (x, y), (x + 20, y + 14), int(rng.integers(0, 255)), -1)
    fps, still, total = 25, ((0, 61), (67, 130)), 130
    with tempfile.TemporaryDirectory() as t:
        raw = os.path.join(t, "raw")
        with open(raw, "wb") as f:                # still, a pan of six seconds, still; a clock in the corner
            for i in range(total * fps):
                sec = i / fps
                x = int(round(400 * min(1.0, max(0.0, (sec - 61) / 6))))
                im = wall[100:370, 100 + x:580 + x].copy()
                im[:20, :20] = int(sec) % 250
                f.write(im.tobytes())
        src = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "480x270", "-r", str(fps), "-i", raw,
               "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-sc_threshold", "0", "-b:v", "1M"]
        often, seldom, stream = (os.path.join(t, n) for n in ("often.MP4", "seldom.mp4", "often.ts"))
        jobs = [subprocess.Popen(src + ["-g", str(g), out]) for g, out in ((12, often), (250, seldom), (12, stream))]
        for j in jobs:
            j.wait()
        check("key frames are used when they come often enough", evcam.by_keys(often, 2.0) and not evcam.by_keys(often, 0.5))
        check("a file with few key frames is read in full", not evcam.by_keys(seldom, 2.0))
        check("a stream without an index is read in full", not evcam.by_keys(stream, 2.0))
        info, times, quick = evcam.scan_file(often, 2.0)
        real, evcam.by_keys = evcam.by_keys, lambda path, step: False
        try:
            _, times_full, full = evcam.scan_file(often, 2.0)
        finally:
            evcam.by_keys = real
        same = len(quick) == len(full) and np.array_equal(times, times_full)
        late = np.abs(quick[:, 4:16, 4:16].mean((1, 2)) - full[:, 4:16, 4:16].mean((1, 2))) if same else np.array([99.0])
        check("as many samples as in full, within a second of them", same and late.max() < 2.5,
              "%d and %d, clock apart by at most %.1f" % (len(quick), len(full), late.max()))
        spans = evcam.split_still(evcam.Shifter(quick), len(quick), 0.75, 3)
        got = [(float(times[a]), float(times[b])) for a, b in spans]
        check("the still periods are found in the key frames", len(got) == 2 and
              all(abs(a - c) <= 2.5 and -4.5 <= b - e <= 0.5 for (a, b), (c, e) in zip(got, still)), str(got))


def test_photos():
    import argparse
    import json
    import sqlite3
    import tempfile
    try:
        import cv2
    except ImportError:
        print("SKIP  photographs as views: this Python has no OpenCV")
        return
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as t:
        dev, d = os.path.join(t, "dev"), os.path.join(t, "solve")
        os.makedirs(dev)
        rows = []
        for name, w, h, mm, when in (("P_1", 2000, 1334, 24.0, 12.5), ("P_2", 2000, 1334, 24.0, None), ("P_3", 1334, 2000, 50.0, 30.0), ("P_4", 2000, 1334, 200.0, 40.0)):
            cv2.imwrite(os.path.join(dev, name + ".view.jpg"), cv2.resize(rng.integers(0, 255, (60, 90, 3), np.uint8), (w, h)))
            with open(os.path.join(dev, name + ".tif"), "wb") as f:
                f.write(b"deep " + name.encode())
            r = {"name": name, "file": name + ".tif", "view": name + ".view.jpg", "source": "/x/%s.raw" % name, "event": "Club/2021-03-04",
                 "width": w, "height": h, "focal_mm": mm, "focal_px": mm / math.hypot(36, 24) * math.hypot(w, h), "body": "Body", "lens": "Zoom"}
            rows.append(r if when is None else dict(r, t_event=when))
        with open(os.path.join(dev, "photos.json"), "w") as f:
            json.dump({"photos": rows}, f)
        args = argparse.Namespace(dir=d, photos=[os.path.join(dev, "photos.json")], size=1000, only=[], widest=1.5)
        os.makedirs(d)
        evcam.cmd_photos(args)
        evcam.cmd_photos(args)                     # a second run adds nothing
        data, good = evcam.good_periods(d)
        ids = [p["id"] for p in good]
        check("photographs become views, once each, without the narrow one", ids == ["Club-2021-03-04_photo_P_%d" % k for k in (1, 2, 3)] or
              ids == ["Club-2021-03-04_photo_P-%d" % k for k in (1, 2, 3)], str(ids))
        by = {p["id"][-1]: p for p in good}
        check("size and focal length are scaled together", (by["1"]["width"], by["3"]["height"]) == (1000, 1000)
              and abs(by["1"]["focal_px"] - 24 / math.hypot(36, 24) * math.hypot(1000, 667)) < 0.5, "%d wide, %.1f px" % (by["1"]["width"], by["1"]["focal_px"]))
        cams = {r["id"]: r["camera"] for r in data["recordings"]}
        check("photographs at one zoom setting share their lens, others do not, and none counts as a tripod",
              by["1"]["rec"] == by["2"]["rec"] != by["3"]["rec"] and len(set(cams.values())) == 2 and not any(r["tripod"] for r in data["recordings"]))
        check("the moment is kept only where it is known", by["1"].get("t_event") == 12.5 and "t_event" not in by["2"])
        db = os.path.join(t, "c.db")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE cameras (camera_id INTEGER, params BLOB, prior_focal_length INTEGER)")
        con.execute("CREATE TABLE images (name TEXT, camera_id INTEGER)")
        video = {"id": "v", "width": 1920, "height": 1080}
        for i, p in enumerate(good + [video]):
            con.execute("INSERT INTO cameras VALUES (?, ?, 0)", (i, np.array([1.0, 2, 3, 0]).tobytes()))
            con.execute("INSERT INTO images VALUES (?, ?)", (p["id"] + ".png", i))
        con.commit()
        con.close()
        evcam.tell_focals(db, good + [video])
        got = [(np.frombuffer(a)[0], b) for a, b in sqlite3.connect(db).execute("SELECT params, prior_focal_length FROM cameras ORDER BY camera_id")]
        check("the camera's own focal length is the starting value, for photographs only",
              all(abs(g[0] - p["focal_px"]) < 1e-9 and g[1] == 1 for g, p in zip(got, good)) and got[-1] == (1.0, 0), str([round(g[0], 1) for g in got]))


def main():
    rng = np.random.default_rng(7)
    test_five_point(rng)
    test_same_centre(rng)
    test_still_and_stack(rng)
    test_coverage()
    test_photos()
    test_scan_by_keys()
    test_tracks(np.random.default_rng(13))
    test_places(rng)
    test_behind(rng)
    test_wild(rng)
    test_take(rng)
    test_noted_focal(np.random.default_rng(11))
    test_page(rng)
    test_display(rng)
    test_solve(rng)
    test_whole_start(np.random.default_rng(17))
    test_long_tracks(np.random.default_rng(19))
    test_moved_things(np.random.default_rng(23))
    test_second_chance(np.random.default_rng(29))
    test_export_again()
    print("FAILED: %s" % ", ".join(FAILED) if FAILED else "all passed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
