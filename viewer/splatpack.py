#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pack a Gaussian splat PLY into the viewer's compact form.

    python3 viewer/splatpack.py room.ply room.splat [--max 600000] [--seen-property NAME]

Writes two files:

  room.splat   32 bytes a splat (the common ".splat" layout): position 3 x float32,
               scale 3 x float32 (lengths, not logarithms), colour RGBA 4 x uint8
               (alpha is the opacity), rotation 4 x uint8 (w x y z, 128 + 128 * q).
  room.seen    one byte a splat, same order: the number of camera positions that
               saw it, capped at 255. Only written when the PLY has such a count.

Splats are ordered most important first (opaque and large). The start of the file
is therefore a thinned room: a headset loads only as many bytes as it can draw.

Colour keeps only the base term; view-dependent terms (f_rest_*) are dropped.

Needs numpy.
"""
import argparse
import os
import re
import sys

import numpy as np

SH_C0 = 0.28209479177387814
SEEN_NAMES = ["seen", "support", "n_seen", "n_views", "num_views", "views", "view_count", "n_cams", "n_cameras", "coverage"]
PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "<i2", "int16": "<i2",
    "ushort": "<u2", "uint16": "<u2", "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


def read_ply(path):
    """Read the vertex element of a binary little-endian PLY as a numpy record array."""
    with open(path, "rb") as f:
        head = b""
        while True:
            line = f.readline()
            if not line:
                raise ValueError("%s: no end of header" % path)
            head += line
            if line.strip() == b"end_header":
                break
            if len(head) > 1 << 20:
                raise ValueError("%s: header too long" % path)
        lines = head.decode("ascii", "replace").splitlines()
        if not lines or lines[0].strip() != "ply":
            raise ValueError("%s: not a PLY file" % path)
        fmt, count, fields, element, first = None, 0, [], None, True
        for line in lines:
            w = line.split()
            if not w:
                continue
            if w[0] == "format":
                fmt = w[1]
            elif w[0] == "element":
                element = w[1]
                if element == "vertex":
                    if not first:
                        raise ValueError("%s: the vertex element must come first" % path)
                    count = int(w[2])
                first = False
            elif w[0] == "property" and element == "vertex":
                if w[1] == "list" or w[1] not in PLY_TYPES:
                    raise ValueError("%s: property type %s is not supported" % (path, w[1]))
                fields.append((w[2], PLY_TYPES[w[1]]))
        if fmt != "binary_little_endian":
            raise ValueError("%s: only binary little-endian PLY files are read (this is %s)" % (path, fmt))
        data = np.fromfile(f, dtype=np.dtype(fields), count=count)
        if len(data) != count:
            raise ValueError("%s: the file is shorter than its header says" % path)
    return data


def splat_arrays(v, seen_property=None, point_size=0.01):
    """From PLY records: positions, scales, unit quaternions (w x y z), RGBA 0..1, camera counts or None."""
    names = v.dtype.names
    n = len(v)
    pos = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    if all(k in names for k in ("scale_0", "rot_0", "opacity", "f_dc_0")):
        scale = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float64)).astype(np.float32)
        rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float64)
        norm = np.linalg.norm(rot, axis=1, keepdims=True)
        norm[norm == 0] = 1
        rot = rot / norm
        rgb = 0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1).astype(np.float64)
        alpha = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    else:                                   # a plain coloured point cloud
        scale = np.full((n, 3), point_size, np.float32)
        rot = np.tile(np.array([1.0, 0, 0, 0]), (n, 1))
        if "red" in names:
            rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.float64) / 255.0
        else:
            rgb = np.full((n, 3), 0.8)
        alpha = np.ones(n)
    rgba = np.clip(np.concatenate([rgb, alpha[:, None]], 1), 0, 1)
    name = seen_property if seen_property else next((s for s in SEEN_NAMES if s in names), None)
    if seen_property and seen_property not in names:
        raise ValueError("the PLY has no property called %s" % seen_property)
    seen = v[name].astype(np.float64) if name else None
    return pos, scale, rot, rgba, seen


def importance(scale, rgba):
    """Opaque and large: what a thinned room should keep."""
    s = scale.astype(np.float64)
    return rgba[:, 3] * (s[:, 0] * s[:, 1] + s[:, 1] * s[:, 2] + s[:, 0] * s[:, 2])


def thin_order(weight):
    """The order in which splats are kept when the room is thinned.

    A draw without replacement in which a splat's chance of coming early grows with its
    weight: the start of the order keeps what covers most, and still has some of everything.
    (A strict "largest first" order drops whole surfaces made of small splats.) The draw is
    fixed: the same file gives the same order, here and in the viewer's PLY reader."""
    x = np.arange(1, len(weight) + 1, dtype=np.uint64)
    mask = np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x7FEB352D)) & mask
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x846CA68B)) & mask
    x ^= x >> np.uint64(16)
    u = (x.astype(np.float64) + 0.5) / 4294967296.0
    return np.argsort(-np.log(u) / np.maximum(weight, 1e-12), kind="stable")


def pack(ply_path, out_path, seen_path=None, most=None, seen_property=None, min_opacity=0.0, seen_file=None, cuts=()):
    """Write the compact file (and the camera-count file). Returns (splats written, splats in the PLY, has counts).

    seen_file: camera counts as one byte per splat in the PLY's order, when they are not a PLY property.
    cuts: what to leave out, as "x<-5.5" or "z>3": splats whose centre lies there, in the PLY's own coordinates."""
    v = read_ply(ply_path)
    pos, scale, rot, rgba, seen = splat_arrays(v, seen_property)
    if seen_file:
        seen = np.fromfile(seen_file, dtype=np.uint8).astype(np.float64)
        if len(seen) != len(v):
            raise ValueError("%s has %d counts but the PLY has %d splats" % (seen_file, len(seen), len(v)))
    keep = np.isfinite(pos).all(1) & np.isfinite(scale).all(1) & (rgba[:, 3] >= min_opacity)
    for cut in cuts:
        m = re.fullmatch(r"\s*([xyz])\s*([<>])\s*([-+]?[0-9.]+)\s*", cut)
        if not m:
            raise ValueError('a cut must look like "x<-5.5" or "z>3", not "%s"' % cut)
        along, edge = pos[:, "xyz".index(m[1])], float(m[3])
        keep &= ~(along < edge) if m[2] == "<" else ~(along > edge)
    order = thin_order(importance(scale, rgba))
    order = order[keep[order]]
    if most:
        order = order[:most]
    n = len(order)
    out = np.zeros(n, dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    out["pos"] = pos[order]
    out["scale"] = scale[order]
    out["rgba"] = np.clip(np.rint(rgba[order] * 255), 0, 255).astype(np.uint8)
    out["rot"] = np.clip(np.rint(rot[order] * 128 + 128), 0, 255).astype(np.uint8)
    out.tofile(out_path)
    if seen is not None:
        if seen_path is None:
            seen_path = os.path.splitext(out_path)[0] + ".seen"
        np.clip(np.rint(seen[order]), 0, 255).astype(np.uint8).tofile(seen_path)
    return n, len(v), seen is not None


def main():
    ap = argparse.ArgumentParser(description="Pack a Gaussian splat PLY into the viewer's compact form.")
    ap.add_argument("ply")
    ap.add_argument("out", help="compact file to write (.splat)")
    ap.add_argument("--seen", help="camera-count file to write (default: OUT with .seen)")
    ap.add_argument("--max", type=int, default=None, help="keep at most this many splats (the most important)")
    ap.add_argument("--seen-property", default=None, help="name of the PLY property that counts camera positions")
    ap.add_argument("--seen-file", default=None, help="camera counts as a file of one byte per splat, in the PLY's order")
    ap.add_argument("--min-opacity", type=float, default=0.0, help="drop splats fainter than this (0..1)")
    ap.add_argument("--cut", action="append", default=[], metavar="WHERE", help='leave out the splats that lie there, e.g. --cut "x<-5.5" (may be repeated)')
    args = ap.parse_args()
    try:
        n, total, has_seen = pack(args.ply, args.out, args.seen, args.max, args.seen_property, args.min_opacity, args.seen_file, args.cut)
    except (OSError, ValueError) as e:
        print("splatpack.py: %s" % e, file=sys.stderr)
        return 1
    print("%d of %d splats written to %s (%.1f MB)%s" % (
        n, total, args.out, n * 32 / 1e6, "; camera counts written too" if has_seen else "; the PLY has no camera counts"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
