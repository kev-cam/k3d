#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evmix - one clear speech track from every microphone of an event, with the stems kept.

  evmix.py EVENT.json -o OUTDIR [options]

EVENT.json is the timeline "evsync.py scan" writes. Every channel of every recording in it is one
microphone. Everything is written on the event clock (the reference recording's own timestamps)
at 48 kHz; sample 0 is event time "t0" (see stems.json).

  OUTDIR/stems/*.wav    each microphone moved onto the event clock with its clock drift corrected,
                        otherwise untouched (float WAV; a stem covers only its own span)
  OUTDIR/stems.json     what each stem is, where it starts, which clock it used, clipped stretches
  OUTDIR/delays.json    each microphone's delay to the reference microphone over time
  OUTDIR/segments.json  when the speaker talks, when someone in the audience talks, when nobody does
  OUTDIR/mix.wav        one speech track from all microphones (24-bit)
  OUTDIR/mix_plain.wav  the same before the noise gate (with --plain)
  OUTDIR/room.wav       room tone: the steady noise the gate took out of the mix (with --room);
                        mix_plain = mix + room wherever the audience was not levelled
  OUTDIR/report.md, report.json   measures before and after, and the list of repaired stretches
  OUTDIR/ab/            short A/B clips: best single microphone, then the mix

How the mix is made (no neural processing, nothing generated; it only delays, weights and attenuates):
  1. each microphone is delayed to line up with the reference microphone, following the talker;
  2. mains hum is notched out where a steady line is found;
  3. in each frequency band the microphones are added with weights that follow how clean each one
     is at that moment (one sound heard by all plus each microphone's own noise);
  4. clipped stretches and dropouts get weight zero, so the other microphones fill them in;
  5. steady noise left in the sum is turned down, by a limited amount (--gate-db).

Options:
  --skip PATTERN   leave out files whose name matches (may be repeated)
  --remap A=B      read files recorded under path A from path B
  --span ref|union cover the reference recording (default) or everything
  --ref NAME       use this stem (file name or id) as the reference microphone
  --from STAGE     redo from: stems, analyse, mix, finish (earlier results are reused)
  --no-trim        do not correct leftover clock drift found while tracking delays
  --no-level       do not bring audience stretches up to the speaker's level (the gain used is listed)
  --threads N      processes to use at once (default 4); the result does not depend on N

Needs ffmpeg/ffprobe, numpy, scipy.
"""
import argparse, fnmatch, json, os, re, shutil, struct, subprocess, sys, time
import multiprocessing as mp
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # the work is split by process (--threads), not inside numpy
import numpy as np
import scipy.fft as sfft
from scipy import signal
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, uniform_filter1d, median_filter, percentile_filter
from numpy.lib.stride_tricks import sliding_window_view

SR = 48000            # output rate
ASR = 16000           # analysis rate (delays, levels)
FR = 320              # level frame at ASR: 20 ms
GWIN, GHOP, GUP = 16384, 8192, 4     # delay tracking: 1.02 s windows every 0.51 s, lags to 1/64000 s
NF, HOP = 4096, 1024  # mixing frames: 85 ms, every 21 ms
HB = 192              # model block: 2*HB frames (8.2 s), a new one every HB frames
WORKERS = 1           # threads inside one FFT call
PROCS = 4             # processes for the parts that split by recording, microphone or stretch of time
_CTX = {}             # what those processes share (they are forked, so they see it as it was then)


def die(msg):
    sys.exit("evmix: " + msg)


def pmap(fn, items):
    """fn over items, in order, on up to PROCS processes. fn reads what it needs from _CTX."""
    items = list(items)
    if PROCS <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    with mp.get_context("fork").Pool(min(PROCS, len(items))) as pool:
        return pool.map(fn, items, chunksize=1)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- files

class WavOut:
    """A WAV file written in pieces. kind: f32 (float), s24 or s16. The header is 80 bytes."""

    def __init__(self, path, sr=SR, ch=1, kind="f32"):
        self.f, self.sr, self.ch, self.kind = open(path, "wb"), sr, ch, kind
        self.bps = {"f32": 4, "s24": 3, "s16": 2}[kind]
        self.n = 0
        self.f.write(b"\0" * 80)

    def write(self, x):
        x = np.asarray(x)
        if self.kind == "f32":
            b = x.astype("<f4").tobytes()
        elif self.kind == "s16":
            b = np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2").tobytes()
        else:
            v = np.clip(np.round(x.astype(np.float64) * 8388607.0), -8388608, 8388607).astype("<i4")
            b = v.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        self.f.write(b)
        self.n += len(b)

    def close(self):
        n, f = self.n, self.f
        if n % 2:
            f.write(b"\0")
        fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3 if self.kind == "f32" else 1, self.ch, self.sr,
                          self.sr * self.ch * self.bps, self.ch * self.bps, self.bps * 8)
        if n + 80 < 0xFFFFFFF0:
            head = (struct.pack("<4sI4s", b"RIFF", n + n % 2 + 72, b"WAVE") + struct.pack("<4sI", b"JUNK", 28)
                    + b"\0" * 28 + fmt + struct.pack("<4sI", b"data", n))
        else:                       # over 4 GB: RF64
            head = (struct.pack("<4sI4s", b"RF64", 0xFFFFFFFF, b"WAVE")
                    + struct.pack("<4sIQQQI", b"ds64", 28, n + n % 2 + 72, n, n // (self.ch * self.bps), 0)
                    + fmt + struct.pack("<4sI", b"data", 0xFFFFFFFF))
        f.seek(0)
        f.write(head)
        f.close()


def stem_map(path):
    """A stem written by WavOut (mono float) as an array on disk."""
    with open(path, "rb") as f:
        head = f.read(80)
    if len(head) < 80 or head[72:76] != b"data":
        die(f"{path} is not a stem written by evmix")
    return np.memmap(path, "<f4", "r", offset=80)


def probe_audio(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                        "stream=sample_rate,channels,codec_name", "-of", "json", path],
                       capture_output=True, text=True)
    try:
        s = json.loads(r.stdout)["streams"][0]
        return int(s["sample_rate"]), int(s["channels"]), s.get("codec_name", "")
    except Exception:
        die(f"cannot read the audio of {path}: {r.stderr.strip()}")


TS_EXT = (".mts", ".m2ts", ".ts")


def decode(rec, tmp):
    """Decode a recording (one file, or the chain of files a camera split it into) to raw float
    samples at its own rate. Sample 0 is the first file's first audio timestamp."""
    files = [c["file"] for c in rec["files"]]
    sr, ch, codec = probe_audio(files[0])
    rec["lossy"] = not codec.startswith("pcm")
    extra = []
    if sr > SR:                     # faster than the output: let ffmpeg bring it down first
        extra, sr = ["-ar", str(SR)], SR
    raw = os.path.join(tmp, f"src{rec['index']:02d}.f32")
    key = {"files": files, "bytes": [os.path.getsize(f) for f in files], "sr": sr, "ch": ch}
    try:                            # decoded in an earlier run and kept (--keep-temp): use it again
        with open(raw + ".json") as f:
            had = json.load(f)
        if {k: had[k] for k in key} == key and os.path.getsize(raw) == had["n"] * ch * 4:
            rec.update(raw=raw, sr=sr, ch=ch, n=had["n"])
            return
    except (OSError, ValueError, KeyError):
        pass

    def run(inp, out):
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", inp, "-map", "0:a:0",
                            "-af", "aresample=async=1", *extra, "-f", "f32le", out], capture_output=True)
        if r.returncode:
            die(f"cannot decode {inp}: {r.stderr.decode(errors='replace').strip()[-400:]}")

    if len(files) == 1:
        run(files[0], raw)
    elif all(f.lower().endswith(TS_EXT) for f in files):
        run("concat:" + "|".join(files), raw)       # one continuous stream: no decoder restart at the joins
    else:                                           # place each file by its timestamp
        a0 = rec["files"][0].get("audio_start") or 0.0
        with open(raw, "wb") as f:
            for c in rec["files"]:
                part = raw + ".part"
                run(c["file"], part)
                f.seek(int(round(((c.get("audio_start") or 0.0) - a0) * sr)) * ch * 4)
                with open(part, "rb") as p:
                    shutil.copyfileobj(p, f, 1 << 24)
                os.remove(part)
    n = os.path.getsize(raw) // (4 * ch)
    want = sum(c.get("duration") or 0.0 for c in rec["files"])
    if want and abs(n / sr - want) > 0.25:
        log(f"   note: decoded {n / sr:.2f} s, the timeline says {want:.2f} s")
    with open(raw + ".json", "w") as f:
        json.dump(dict(key, n=n), f)
    rec.update(raw=raw, sr=sr, ch=ch, n=n)


# ----------------------------------------------------------------------------- resampling

_UPH = None
_LAG = None


def _tables():
    global _UPH, _LAG
    if _UPH is None:
        _UPH = (signal.firwin(4 * 40 + 1, 0.25, window=("kaiser", 9.0)) * 4).astype(np.float32)
        nodes = np.arange(-2, 4)
        _LAG = []
        for k in range(6):
            others = np.delete(nodes, k)
            _LAG.append(np.poly(others) / np.prod(nodes[k] - others))
    return _UPH, _LAG


def interp(src, pos):
    """Values of src (samples, channels) at fractional sample positions pos. Outside src: 0.
    Four times oversampling, then a 6-point Lagrange interpolator: flat to about 20 kHz."""
    h, lag = _tables()
    half = (len(h) - 1) // 2
    nsrc = src.shape[0]
    m = half // 4 + 4
    a = int(np.floor(pos.min())) - m
    b = int(np.ceil(pos.max())) + m + 1
    seg = np.zeros((b - a, src.shape[1]), np.float32)
    lo, hi = max(a, 0), min(b, nsrc)
    if hi > lo:
        seg[lo - a:hi - a] = src[lo:hi]
    up = signal.upfirdn(h, seg, up=4, axis=0)[half:half + 4 * len(seg)]
    q = (pos - a) * 4.0
    i = np.floor(q).astype(np.int64)
    f = (q - i).astype(np.float32)
    y = np.zeros((len(pos), src.shape[1]), np.float32)
    for k in range(6):
        y += np.polyval(lag[k], f).astype(np.float32)[:, None] * up[i - 2 + k]
    y[(pos < 0) | (pos > nsrc - 1)] = 0
    return y


# ----------------------------------------------------------------------------- the timeline

def load_event(path, skip, remap):
    with open(path) as f:
        ev = json.load(f)
    cams = ev.get("cameras") or die("the timeline lists no recordings")

    def fix(p):
        for a, b in remap:
            if p.startswith(a):
                return b + p[len(a):]
        return p

    recs, by_index, left_out = [], {}, []
    for o in ev.get("left_out") or []:          # what the timeline itself left out (copies, finished edits)
        left_out.append({"file": os.path.basename(o.get("file", "?")), "why": "left out by the timeline: " + str(o.get("why", ""))})
    sidecar = {f for e in ev.get("same_clock") or [] if e.get("kind") == "sidecar" for f in e.get("files", [])}
    for i, c in enumerate(cams):
        same_as = c.get("sync", {}).get("same_clock_as")
        c = dict(c, file=fix(c["file"]))
        name = os.path.basename(c["file"])
        if i and (c["file"] == fix(cams[0]["file"]) or any(fnmatch.fnmatch(name, p) for p in skip)):
            left_out.append({"file": name, "why": "left out by request"})
            continue
        if i and same_as and cams[i]["file"] in sidecar:
            left_out.append({"file": name, "why": f"the sound of {os.path.basename(same_as)} saved as its own file"})
            continue
        if not os.path.isfile(c["file"]):
            if i == 0:
                die(f"the reference recording is missing: {c['file']}")
            left_out.append({"file": name, "why": "file not found"})
            continue
        ir = c.get("in_recording")
        if i == 0:
            recs.append({"files": [c], "rate": 1.0, "offset": 0.0, "ref": True})
        elif ir:
            r = by_index.get(ir["index"])
            if r is None:
                r = by_index[ir["index"]] = {"files": [], "rate": ir["rate"], "offset": ir["offset"], "ref": False}
                recs.append(r)
            r["files"].append(c)
        elif c.get("sync", {}).get("ok"):
            recs.append({"files": [c], "rate": c["sync"]["rate"], "offset": c["sync"]["offset"], "ref": False})
        else:
            left_out.append({"file": name, "why": "not synced in the timeline"})
    for k, r in enumerate(recs):
        r["files"].sort(key=lambda c: c.get("audio_start") or 0.0)
        r["index"] = k
        r["a0"] = r["files"][0].get("audio_start") or 0.0
        r["clock"] = k
        r["audio_only"] = all(not c.get("video") and c.get("video_start") is None for c in r["files"])
        r["fit"] = r["files"][0].get("sync", {}).get("residual_ms", 0.0)
        r["same_as"] = fix(r["files"][0].get("sync", {}).get("same_clock_as") or "")
    return recs, left_out


def share_clocks(recs):
    """Files of equal length, rate and start written by one multitrack recorder share a clock."""
    for i, a in enumerate(recs):
        for b in recs[i + 1:]:
            named = any(x["same_as"] and x["same_as"] in [c["file"] for c in y["files"]] for x, y in ((a, b), (b, a)))
            if named or (a["audio_only"] and b["audio_only"] and len(a["files"]) == 1 and len(b["files"]) == 1
                         and a["n"] == b["n"] and a["sr"] == b["sr"] and a["a0"] == b["a0"]
                         and abs(a["rate"] - b["rate"]) < 100e-6 and abs(a["offset"] - b["offset"]) < 0.05):
                old = b["clock"]
                for r in recs:
                    if r["clock"] == old:
                        r["clock"] = a["clock"]
    for cl in {r["clock"] for r in recs}:
        grp = [r for r in recs if r["clock"] == cl]
        if len(grp) > 1:
            lead = next((r for r in grp if r["ref"]), min(grp, key=lambda r: r["fit"] or 1e9))
            for r in grp:
                r["rate"], r["offset"] = lead["rate"], lead["offset"]


def runs_of(mask, minlen):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (b - a) >= minlen
    return a[keep], b[keep]


def merge(iv, gap):
    """Merge [start, end, count] intervals closer than gap."""
    out = []
    for a, b, n in sorted(iv):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
            out[-1][2] += n
        else:
            out.append([a, b, n])
    return out


def find_clipping(x, lossy):
    """Runs of samples stuck at the channel's ceiling. Returns ([first, end, count] in samples, peak)."""
    CH = 1 << 22
    peak = 0.0
    for a in range(0, len(x), CH):
        peak = max(peak, float(np.abs(x[a:a + CH]).max()))
    if peak < 0.25:
        return [], peak
    out, loose = [], []
    for a in range(0, len(x), CH):
        lo = max(a - 64, 0)
        seg = np.asarray(x[lo:a + CH + 64])
        for sgn in (1, -1):
            s, e = runs_of(sgn * seg >= peak * (1 - 5e-5), 1)          # exactly on the ceiling
            out += [[int(lo + i), int(lo + j), int(j - i)] for i, j in zip(s, e)]
            if lossy:                                                  # a codec blurs the flat top
                s, e = runs_of(sgn * seg >= peak * 0.99, 8)
                loose += [[int(lo + i), int(lo + j), int(j - i)] for i, j in zip(s, e)]
    out = merge(out, 0)
    if sum(e - s for s, e, _ in out) < 8:                              # a few samples are just the loudest peak
        out = []
    if len(merge(loose, 0)) >= 5:
        out += loose
    out = merge(out, 0)
    for o in out:
        o[2] = o[1] - o[0]
    return out, peak


# ----------------------------------------------------------------------------- stage 1: stems

def render(rec, st, outdir):
    """Write the stems of one recording on the event clock. Returns the microphone records."""
    raw = np.memmap(rec["raw"], np.float32, "r").reshape(-1, rec["ch"])
    sr, a0, rate, off = rec["sr"], rec["a0"], rec["rate"], rec["offset"]
    t0, N = st["t0"], st["samples"]
    n0 = max(int(np.ceil((rate * a0 + off - t0) * SR)), 0)
    n0 += (-n0) % 3
    n1 = min(int(np.floor((rate * (a0 + (rec["n"] - 1) / sr) + off - t0) * SR)), N - 1)
    length = n1 - n0 + 1
    if length < SR:
        return []
    base = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.splitext(os.path.basename(rec["files"][0]["file"]))[0])
    mics, outs = [], []
    for c in range(rec["ch"]):
        name = f"{rec['index']:02d}_{base}_c{c + 1}.wav"
        mics.append({"id": f"m{rec['index']:02d}{chr(97 + c)}", "file": "stems/" + name, "recording": rec["index"],
                     "channel": c + 1, "clock": rec["clock"], "first_sample": n0, "samples": length,
                     "start": t0 + n0 / SR, "source_rate": sr,
                     "source": [os.path.basename(f["file"]) for f in rec["files"]]})
        outs.append(WavOut(os.path.join(outdir, "stems", name)))
    CH = 1 << 20
    for k in range(0, length, CH):
        n = n0 + k + np.arange(min(CH, length - k), dtype=np.float64)
        y = interp(raw, ((t0 + n / SR - off) / rate - a0) * sr)
        for c, o in enumerate(outs):
            o.write(y[:, c])
    for o in outs:
        o.close()
    return mics


def _decode_one(k):
    r = _CTX["recs"][k]
    log("decoding", ", ".join(os.path.basename(c["file"]) for c in r["files"]))
    decode(r, _CTX["tmp"])
    return {f: r[f] for f in ("raw", "sr", "ch", "n", "lossy")}


def _render_one(k):
    """Stems of one recording, with its clipped stretches in event time."""
    r, st = _CTX["recs"][k], _CTX["st"]
    log("stems of", os.path.basename(r["files"][0]["file"]), f"({r['ch']} channels, {r['sr']} Hz)")
    mics = render(r, st, _CTX["outdir"])
    raw = np.memmap(r["raw"], np.float32, "r").reshape(-1, r["ch"])
    ev = lambda j: r["rate"] * (r["a0"] + j / r["sr"]) + r["offset"]
    for m in mics:
        runs, peak = find_clipping(raw[:, m["channel"] - 1], r["lossy"])
        m["peak"] = round(peak, 5)
        m["clipped"] = [[round(ev(s), 4), round(ev(e), 4), n] for s, e, n in
                        merge([[s, e, n] for s, e, n in runs], 0.05 * r["sr"])]
        m["clipped_samples"] = int(sum(n for _, _, n in runs))
    return mics


def stage_stems(a, outdir, tmp):
    recs, left_out = load_event(a.event, a.skip, a.remap)
    os.makedirs(os.path.join(outdir, "stems"), exist_ok=True)
    _CTX.update(recs=recs, tmp=tmp, outdir=outdir)
    for r, got in zip(recs, pmap(_decode_one, range(len(recs)))):
        r.update(got)
    share_clocks(recs)
    ref = recs[0]
    if a.span == "union":
        t0 = min(r["rate"] * r["a0"] + r["offset"] for r in recs)
        t1 = max(r["rate"] * (r["a0"] + r["n"] / r["sr"]) + r["offset"] for r in recs)
    else:
        t0, t1 = ref["a0"], ref["a0"] + ref["n"] / ref["sr"]
    st = {"version": 1, "sample_rate": SR, "t0": t0, "samples": int((t1 - t0) * SR),
          "time": "sample k of a stem is event time start + k / sample_rate; sample n of mix.wav is t0 + n / sample_rate",
          "event": os.path.abspath(a.event), "stems": [], "copies": [], "left_out": left_out, "recordings": []}
    _CTX.update(st=st)
    for r, mics in zip(recs, pmap(_render_one, range(len(recs)))):
        if not mics:
            left_out.append({"file": os.path.basename(r["files"][0]["file"]), "why": "outside the event span"})
        st["stems"] += mics
        st["recordings"].append({k: r[k] for k in ("index", "rate", "offset", "a0", "sr", "ch", "n", "clock", "raw", "lossy")}
                                | {"files": [{"file": c["file"]} for c in r["files"]], "rate0": r["rate"], "offset0": r["offset"]})
    if not st["stems"]:
        die("no microphone overlaps the event span")
    return st


# ----------------------------------------------------------------------------- stage 2: analysis

def a16_path(tmp, m):
    return os.path.join(tmp, m["id"] + ".a16")


def make_a16(m, outdir, tmp):
    """The stem at 16 kHz, plus 20 ms speech-band levels and dropouts."""
    x = stem_map(os.path.join(outdir, m["file"]))
    n16 = len(x) // 3
    CH, MG = 3 << 20, 3 * 512
    with open(a16_path(tmp, m), "wb") as f:     # written in order: a writable map fails on some mounts
        for s in range(0, n16 * 3, CH):
            lo, hi = max(s - MG, 0), min(s + CH + MG, n16 * 3)
            y = signal.resample_poly(np.asarray(x[lo:hi], np.float32), 1, 3)
            c = min(CH, n16 * 3 - s) // 3
            f.write(y[(s - lo) // 3:(s - lo) // 3 + c].astype("<f4").tobytes())
    return np.memmap(a16_path(tmp, m), np.float32, "r")


def level_frames(x16, off, nfr):
    """20 ms speech-band (300-3400 Hz) power on the event's frame grid, and 5 ms full-band power."""
    sos = signal.butter(4, [300, 3400], "bandpass", fs=ASR, output="sos")
    E = np.full(nfr, np.nan, np.float32)
    R = np.full(nfr * 4, np.nan, np.float32)
    zi = np.zeros((sos.shape[0], 2))
    skip = (-off) % FR
    if skip:
        _, zi = signal.sosfilt(sos, x16[:skip], zi=zi)
    CH = FR * 8192
    for s in range(skip, len(x16) - FR + 1, CH):
        seg = np.asarray(x16[s:s + CH], np.float64)
        seg = seg[:len(seg) // FR * FR]
        y, zi = signal.sosfilt(sos, seg, zi=zi)
        f0 = (off + s) // FR
        k = min(len(seg) // FR, nfr - f0)
        if k <= 0:
            break
        E[f0:f0 + k] = (y.reshape(-1, FR) ** 2).mean(1)[:k]
        R[f0 * 4:(f0 + k) * 4] = (seg.reshape(-1, FR // 4) ** 2).mean(1)[:k * 4]
    return E, R


def find_dropouts(R, t0):
    """Stretches where the level falls 30 dB under the channel's own noise floor (or to digital zero)."""
    ok = np.isfinite(R)
    pos = R[ok & (R > 0)]
    if len(pos) < 100:
        return []
    floor = np.percentile(pos, 10)
    idx = np.flatnonzero(ok)
    bad = np.zeros(len(R), bool)
    bad[ok] = R[ok] < floor / 1000.0
    bad[:idx[0] + 10] = False
    bad[idx[-1] - 10:] = False
    s, e = runs_of(bad, 2)
    return [[round(t0 + i * 0.005, 3), round(t0 + j * 0.005, 3), int(j - i)] for i, j in
            merge([[int(i), int(j), 0] for i, j in zip(s, e)], 4)]


def line_spectrum(x, nseg=96, nf=1 << 17):
    """Median fine spectrum (0.37 Hz bins up to 2.3 kHz): steady tones stand out, speech does not.
    Scaled so that a steady sine of amplitude A reads A*A at its bin. Under 22 s there are too
    few spectra to tell a steady tone from a held vowel: none is given."""
    if len(x) < 8 * nf:
        return None
    starts = np.linspace(0, len(x) - nf, min(nseg, max(1, len(x) // nf))).astype(int)
    w = np.hanning(nf)
    kmax = int(2300 * nf / SR)
    P = np.empty((len(starts), kmax), np.float32)
    for i, s in enumerate(starts):
        P[i] = np.abs(sfft.rfft(np.asarray(x[s:s + nf], np.float64) * w)[:kmax]) ** 2
    return np.median(P, axis=0) * 4 / w.sum() ** 2


def find_hum(P, nf=1 << 17):
    """Mains hum in a line spectrum. Returns {"f0", "lines": [[Hz, dB], ...], "level_db"} or None."""
    if P is None:
        return None
    df = SR / nf
    floor = median_filter(P, size=2 * int(20 / df) + 1, mode="nearest") + 1e-30
    prom = P / floor
    best = (-np.inf, 50.0)
    for nominal in (50.0, 60.0):
        for f0 in np.arange(nominal - 0.6, nominal + 0.6, 0.02):
            sc = 0.0
            for k in range(1, 7):
                i = int(round(k * f0 / df))
                h = max(1, int(round(0.001 * k * f0 / df)))
                sc += np.log10(prom[i - h:i + h + 1].max())
            if sc > best[0]:
                best = (sc, f0)
    f0 = best[1]
    lines = []
    for k in range(1, int(2200 / f0)):
        i = int(round(k * f0 / df))
        h = max(2, int(round(0.002 * k * f0 / df)))
        j = i - h + int(np.argmax(P[i - h:i + h + 1]))
        if prom[j] >= 8 and P[j] >= P[j - 1] and P[j] >= P[j + 1]:
            lines.append([round(j * df, 2), float((P[j] - floor[j]) / 2)])
    strong = [l for l in lines if l[1] > 0]
    if len(strong) < 2:
        return None
    level = 10 * np.log10(sum(l[1] for l in strong))
    return {"f0": round(f0, 2), "level_db": round(float(level), 1),
            "lines": [[l[0], round(10 * np.log10(l[1]), 1)] for l in strong]}


def notch_sos(lines):
    sos = []
    for f, _ in lines:
        b, a_ = signal.iirnotch(f, f / max(1.2, 0.003 * f), fs=SR)
        sos.append(signal.tf2sos(b, a_))
    return np.vstack(sos) if sos else None


def find_copies(mics, a16, lo16):
    """Channels that are copies of another channel (same sound, sample for sample). Returns {id: id kept}."""
    copies = {}
    for i, a in enumerate(mics):
        for b in mics[i + 1:]:
            if a["id"] in copies or b["id"] in copies:
                continue
            s = max(lo16[a["id"]], lo16[b["id"]])
            e = min(lo16[a["id"]] + len(a16[a["id"]]), lo16[b["id"]] + len(a16[b["id"]]))
            L = 4 * ASR
            if e - s < 2 * L:
                continue
            cc = []
            for p in np.linspace(s, e - L, 7).astype(int)[1:-1]:
                xa = np.asarray(a16[a["id"]][p - lo16[a["id"]]:p - lo16[a["id"]] + L], np.float64)
                xb = np.asarray(a16[b["id"]][p - lo16[b["id"]]:p - lo16[b["id"]] + L], np.float64)
                na, nb = np.linalg.norm(xa), np.linalg.norm(xb)
                if na < 1e-9 or nb < 1e-9:
                    continue
                r = sfft.irfft(sfft.rfft(xa, 2 * L) * np.conj(sfft.rfft(xb, 2 * L)))
                cc.append(max(r[:80].max(), r[-80:].max()) / (na * nb))
            # a copy stays alike in the pauses too; two real microphones side by side do not
            if len(cc) >= 3 and min(cc) > 0.995:
                # keep the one from the longer recording, then the one with more channels, then the first
                ka = (a["samples"], a["nch"], -a["clipped_samples"])
                kb = (b["samples"], b["nch"], -b["clipped_samples"])
                lose, keep = (b, a) if ka >= kb else (a, b)
                copies[lose["id"]] = keep["id"]
    return copies


def gcc_track(x_ref, lo_ref, x_m, lo_m, N16, wt, act, maxlag):
    """Delay of one microphone against the reference for every window: a smooth path (the talker),
    its confidence, and the strongest lag at each moment. Delay > 0: the sound reaches it later."""
    W = len(act)
    L = int(maxlag * ASR) * GUP
    S = np.zeros((W, 2 * L + 1), np.float32)
    ok = np.zeros(W, bool)
    hann = np.hanning(GWIN).astype(np.float32)
    wbin = np.repeat(wt, GWIN // 2 // wt.shape[1], axis=1)       # weights per bin (without the last bin)
    wsum = 2 * wbin.sum(1) + 1e-9

    def frames(x, lo, w0, w1):
        s = np.arange(w0, w1) * GHOP - lo
        good = (s >= 0) & (s + GWIN <= len(x))
        out = np.zeros((w1 - w0, GWIN), np.float32)
        if good.any():
            i = np.flatnonzero(good)
            v = sliding_window_view(x[s[i[0]]:s[i[-1]] + GWIN], GWIN)[::GHOP]
            out[i[0]:i[-1] + 1] = v
        return out * hann, good

    for w0 in range(0, W, 128):
        w1 = min(w0 + 128, W)
        fr, g1 = frames(x_ref, lo_ref, w0, w1)
        fm, g2 = frames(x_m, lo_m, w0, w1)
        good = g1 & g2
        if not good.any():
            continue
        C = sfft.rfft(fm, axis=1, workers=WORKERS) * np.conj(sfft.rfft(fr, axis=1, workers=WORKERS))
        C /= np.abs(C) + 1e-20
        C[:, :-1] *= wbin[w0:w1]
        C[:, -1] = 0
        r = sfft.irfft(C, n=GWIN * GUP, axis=1, workers=WORKERS)
        r = np.concatenate([r[:, -L:], r[:, :L + 1]], axis=1) * (GWIN * GUP / wsum[w0:w1, None])
        S[w0:w1] = np.where(good[:, None], r, 0)
        ok[w0:w1] = good
    nan = np.full(W, np.nan)
    sel = ok & (act > 0.3)
    if sel.sum() < 5:
        return nan, np.zeros(W), nan, np.zeros(W), 0.0
    typ = float(np.median(S[sel].max(1)))
    # path through time on a grid of one 16 kHz sample; small moves free, walking costs a little, jumps a lot
    nb = (2 * L) // GUP
    E = S[:, :nb * GUP].reshape(W, nb, GUP).max(2) * (act * ok)[:, None]
    c1, c2, K = 0.1 * typ, 4.0 * typ, 24
    Hs = np.empty((W, nb), np.float32)
    Hs[0] = E[0]
    for w in range(1, W):
        p = Hs[w - 1]
        Hs[w] = np.maximum(np.maximum(maximum_filter1d(p, 5, mode="nearest"),
                                      maximum_filter1d(p, 2 * K + 1, mode="nearest") - c1), p.max() - c2) + E[w]
    path = np.empty(W, int)
    s = int(np.argmax(Hs[-1]))
    path[-1] = s
    for w in range(W - 1, 0, -1):
        p = Hs[w - 1]
        a0, a1 = max(s - 2, 0), min(s + 3, nb)
        b0, b1 = max(s - K, 0), min(s + K + 1, nb)
        ia, ib, ic = a0 + int(np.argmax(p[a0:a1])), b0 + int(np.argmax(p[b0:b1])), int(np.argmax(p))
        s = max(((p[ia], ia), (p[ib] - c1, ib), (p[ic] - c2, ic)))[1]
        path[w - 1] = s

    def peak(row, j):
        if 0 < j < len(row) - 1:
            den = row[j - 1] - 2 * row[j] + row[j + 1]
            j = j + (0.5 * (row[j - 1] - row[j + 1]) / den if den < 0 else 0.0)
        return (j - L) / (ASR * GUP)

    d, conf, raw, rawq = nan.copy(), np.zeros(W), nan.copy(), np.zeros(W)
    for w in np.flatnonzero(ok):
        lo = max((path[w] - 1) * GUP, 0)
        j = lo + int(np.argmax(S[w, lo:(path[w] + 2) * GUP]))
        d[w], conf[w] = peak(S[w], j), S[w, j]
        j = int(np.argmax(S[w]))
        raw[w], rawq[w] = peak(S[w], j), S[w, j]
    bg = 1.4826 * float(np.median(np.abs(S[sel])))
    good = ok & (act > 0.15) & (conf > max(0.25 * typ, 4 * bg))
    if good.sum() < 5:
        return nan, np.zeros(W), raw, rawq, typ
    idx = np.flatnonzero(ok)
    sm = np.interp(idx, np.flatnonzero(good), d[good])
    sm = uniform_filter1d(median_filter(sm, 5, mode="nearest"), 3, mode="nearest")
    out = nan.copy()
    out[idx] = sm
    return out, np.where(good, conf, 0.0), raw, rawq, typ


def pair_lag(pair):
    """Arrival at one microphone less arrival at another of the same recorder, for every window, in
    seconds: it tells the direction the sound comes from. Not a number where there is too little sound.
    Both run on one clock, so this is the true difference, to some hundredths of a millisecond."""
    c, W, nbd = _CTX, len(_CTX["act"]), 512
    L = int(c["maxlag"] * ASR) * GUP
    hann = np.hanning(GWIN).astype(np.float32)
    fc = (np.arange(nbd) + 0.5) * (ASR / 2 / nbd)
    band = ((fc > 200) & (fc < 6000)).astype(np.float32)

    def spectra(m, w0, w1):
        """Spectrum of each window, read from disk in one go, and which windows the microphone covers."""
        a, n = w0 * GHOP - m["first_sample"] // 3, (w1 - w0 - 1) * GHOP + GWIN
        path = a16_path(c["tmp"], m)
        size = os.path.getsize(path) // 4
        x = np.zeros(n, np.float32)
        lo, hi = max(a, 0), min(a + n, size)
        if hi > lo:
            x[lo - a:hi - a] = np.fromfile(path, np.float32, hi - lo, offset=4 * lo)
        s = a + np.arange(w1 - w0) * GHOP
        return sfft.rfft(sliding_window_view(x, GWIN)[::GHOP] * hann, axis=1), (s >= 0) & (s + GWIN <= size)

    steps = [(w, min(w + 128, W)) for w in range(0, W, 128)]
    power = []
    for m in pair:
        P = np.full((W, nbd), np.nan, np.float32)
        for w0, w1 in steps:
            X, ok = spectra(m, w0, w1)
            P[w0:w1] = np.where(ok[:, None], (np.abs(X[:, :-1]) ** 2).reshape(w1 - w0, nbd, GWIN // 2 // nbd).mean(2), np.nan)
        have = np.isfinite(P[:, 0])
        fl = np.percentile(P[have], 10, axis=0) if have.any() else np.ones(nbd)
        power.append(np.nan_to_num(np.clip((P - 2 * fl) / (P + 1e-20), 0, 1)) * band)
    wt = np.sqrt(power[0] * power[1])
    lag = np.full(W, np.nan)
    for w0, w1 in steps:
        (Xa, oka), (Xb, okb) = (spectra(m, w0, w1) for m in pair)
        C = Xb * np.conj(Xa)
        C /= np.abs(C) + 1e-20
        C[:, :-1] *= np.repeat(wt[w0:w1], GWIN // 2 // nbd, axis=1)
        C[:, -1] = 0
        r = sfft.irfft(C, n=GWIN * GUP, axis=1)
        j = np.concatenate([r[:, -L:], r[:, :L + 1]], axis=1).argmax(1)
        ok = oka & okb & (wt[w0:w1].sum(1) > 0.02 * band.sum())
        lag[w0:w1] = np.where(ok, (j - L) / (ASR * GUP), np.nan)
    return lag


def robust_slope(t, y):
    keep = np.ones(len(t), bool)
    for _ in range(10):
        p, q = np.polyfit(t[keep], y[keep], 1)
        res = y - (p * t + q)
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new = np.abs(res) < max(3.5 * mad, 2e-5)
        if new.sum() < 10 or (new == keep).all():
            break
        keep = new
    return p


def local_floor(E):
    """The quiet level around each 20 ms frame: the gaps between words within 15 s either side.
    A room's background changes over an event (a fan, a projector), so one level for all of it will not do."""
    out = np.full(len(E), np.nan, np.float32)
    idx = np.flatnonzero(np.isfinite(E))
    if len(idx) < 20:
        return out
    a, b = idx[0], idx[-1] + 1
    e = np.nan_to_num(E[a:b], nan=0.0)
    k = len(e) // 10
    low = np.percentile(e[:k * 10].reshape(k, 10), 10, axis=1)           # the quietest of each 0.2 s
    fl = np.repeat(percentile_filter(low, 20, size=min(150, 2 * (k // 2) + 1), mode="nearest"), 10)
    out[a:b] = np.concatenate([fl, np.full(len(e) - len(fl), fl[-1])])
    return out + 1e-14


def _prepare_one(m):
    """16 kHz copy, levels and dropouts of one stem."""
    c = _CTX
    x16 = make_a16(m, c["outdir"], c["tmp"])
    E, R = level_frames(x16, m["first_sample"] // 3, c["nfr"])
    e = E[np.isfinite(E)]
    # how far speech stands over the gaps, 30 s at a time, the middle one of those; the 70th
    # percentile keeps out a loud neighbour or applause
    sw = [10 * np.log10((np.percentile(w, 70) + 1e-14) / (np.percentile(w, 10) + 1e-14))
          for w in (e[i:i + 1500] for i in range(0, max(len(e) - 749, 1), 1500)) if len(w)]
    return E, find_dropouts(R, c["st"]["t0"]), local_floor(E), round(float(np.median(sw)), 1) if sw else 0.0


def _gcc_one(m):
    c = _CTX
    r = c["ref"]
    return gcc_track(c["a16"][r["id"]], c["lo16"][r["id"]], c["a16"][m["id"]], c["lo16"][m["id"]],
                     c["N16"], c["wt"], c["act"], c["maxlag"])


def _rerender_one(r):
    return render(r, _CTX["st"], _CTX["outdir"])


def _hum_one(m):
    return find_hum(line_spectrum(stem_map(os.path.join(_CTX["outdir"], m["file"]))))


def stage_analyse(a, st, outdir, tmp):
    N = st["samples"]
    N16 = N // 3
    nfr = N16 // FR
    recs = {r["index"]: r for r in st["recordings"]}
    mics = st["stems"]
    for m in mics:
        m["nch"] = recs[m["recording"]]["ch"]
    a16, lo16, E, floor = {}, {}, {}, {}
    _CTX.update(st=st, outdir=outdir, tmp=tmp, nfr=nfr, N16=N16, a16=a16, lo16=lo16, maxlag=a.max_lag_ms / 1000)

    def prepare(some):
        for m, (e, drops, fl, sp) in zip(some, pmap(_prepare_one, some)):
            a16[m["id"]] = np.memmap(a16_path(tmp, m), np.float32, "r")
            lo16[m["id"]] = m["first_sample"] // 3
            E[m["id"]], m["dropouts"], floor[m["id"]], m["speech_over_pauses_db"] = e, drops, fl, sp

    log("analysis copies at 16 kHz")
    prepare(mics)
    copies = find_copies(mics, a16, lo16)
    for m in list(mics):
        if m["id"] in copies:
            log(f"   {m['file']} is a copy of {copies[m['id']]}: left out")
            st["copies"].append({"file": m["file"], "source": m["source"], "channel": m["channel"], "copy_of": copies[m["id"]]})
            os.remove(os.path.join(outdir, m["file"]))
            mics.remove(m)

    # reference microphone: the widest swing between speech and pauses among those that span the event
    span = max(m["samples"] for m in mics)
    cands = [m for m in mics if m["samples"] >= 0.8 * span]
    ref = max(cands, key=lambda m: m["speech_over_pauses_db"])
    if a.ref:
        ref = next((m for m in mics if a.ref in (m["id"], os.path.basename(m["file"]))), None) or die(f"no stem called {a.ref}")
    st["reference"] = ref["id"]
    log("reference microphone:", ref["file"])

    # speech weights per window and band from the reference
    W = max((N16 - GWIN) // GHOP + 1, 1)
    tw = (np.arange(W) * GHOP + GWIN / 2) / ASR
    nbd = 512
    Pr = np.full((W, nbd), np.nan, np.float32)
    xr, lr = a16[ref["id"]], lo16[ref["id"]]
    hann = np.hanning(GWIN).astype(np.float32)
    for w in range(W):
        s = w * GHOP - lr
        if s >= 0 and s + GWIN <= len(xr):
            Pr[w] = (np.abs(sfft.rfft(xr[s:s + GWIN] * hann)[:-1]) ** 2).reshape(nbd, -1).mean(1)
    have = np.isfinite(Pr[:, 0])
    fl = np.percentile(Pr[have], 10, axis=0) if have.any() else np.ones(nbd)
    fc = (np.arange(nbd) + 0.5) * (ASR / 2 / nbd)
    band = (fc > 200) & (fc < 6000)
    wt = np.where(have[:, None], np.clip((Pr - 2 * fl) / (Pr + 1e-20), 0, 1), 0) * band
    wt = np.nan_to_num(wt).astype(np.float32)
    act = wt.sum(1) / band.sum()

    tracks = {}
    _CTX.update(ref=ref, wt=wt, act=act)
    rest = [m for m in mics if m is not ref]
    for m, (d, conf, raw, rawq, typ) in zip(rest, pmap(_gcc_one, rest)):
        tracks[m["id"]] = [d, conf, raw, rawq]
        m["gcc_peak"] = round(typ, 3)
        g = conf > 0
        log(f"   delay of {m['id']}: median {np.nanmedian(d[g]) * 1e3:+.3f} ms, {int(g.sum())} good windows, peak {typ:.2f}"
            if g.any() else f"   delay of {m['id']}: could not be tracked")

    # leftover clock drift: a steady slope of the delay over a long recording is the clock, not the talker
    st["trims"] = st.get("trims", [])                  # what an earlier run of this stage already corrected
    if not a.no_trim:
        fit = {ref["clock"]: (0.0, 0.0, 1e9)}            # clock: slope against the reference microphone, pivot, span
        for cl in sorted({m["clock"] for m in mics} - {ref["clock"]}):
            T, Y = [], []
            for m in mics:
                if m["clock"] == cl and m["id"] in tracks:
                    d, conf = tracks[m["id"]][:2]
                    g = conf > 0
                    if g.sum() >= 10:
                        T.append(tw[g])
                        Y.append(d[g] - np.median(d[g]))
            if not T:
                continue
            T, Y = np.concatenate(T), np.concatenate(Y)
            if len(T) < 30 or np.ptp(T) < a.trim_min:
                continue
            b = robust_slope(T, Y)
            if abs(b) > 300e-6:
                log(f"   clock {cl}: slope {b * 1e6:+.1f} ppm is not believable, left alone")
                continue
            # a clock drifts all the time: both halves of the recording must show the same slope.
            # A talker who walks, or a camera that is carried, shows a slope in one part only.
            mid = np.median(T)
            half = [robust_slope(T[s], Y[s]) for s in (T < mid, T >= mid) if s.sum() >= 15]
            slack = max(0.5 * abs(b), 1e-4 / np.ptp(T))
            if len(half) < 2 or max(abs(h - b) for h in half) > slack:
                if abs(b) * np.ptp(T) / 2 >= 4e-5:
                    log(f"   clock {cl}: a slope of {b * 1e6:+.2f} ppm, but not the same in both halves "
                        f"({', '.join(f'{h * 1e6:+.2f}' for h in half)}): something moved, the clock is left alone")
                continue
            fit[cl] = (b, float(np.mean(T)), float(np.ptp(T)))
        evc = st["recordings"][0]["clock"]               # the event clock is the reference recording's, and stays
        if evc not in fit:
            log("   the reference recording's drift against the reference microphone is unknown: no clock is corrected")
            fit = {}
        again, moved = [], {}                            # moved: how far each corrected clock's stems shift, per window
        for cl in sorted(set(fit) - {evc}):
            (b, tc, sp), (be, te, _) = fit[cl], fit[evc]
            beta = b - be
            if abs(beta) * sp / 2 < 4e-5:               # under 0.04 ms at the ends: leave it
                continue
            log(f"   clock {cl}: leftover drift {beta * 1e6:+.2f} ppm, corrected")
            kappa = b * (st["t0"] + tc) - be * (st["t0"] + te)
            moved[cl] = -b * (tw - tc) + be * (tw - te)
            for r in st["recordings"]:
                if r["clock"] == cl:
                    r["offset"] = r["offset"] * (1 - beta) + kappa
                    r["rate"] = r["rate"] * (1 - beta)
                    again.append(r)
            had = next((t for t in st["trims"] if t["clock"] == cl), None)
            if had:
                had["ppm"] = round(had["ppm"] + beta * 1e6, 3)
            else:
                st["trims"].append({"clock": cl, "ppm": round(beta * 1e6, 3), "about": round(st["t0"] + tc, 2)})
        if again:
            log(f"   writing the stems of {len(again)} recordings again on the corrected clocks")
            changed = []
            for r, new in zip(again, pmap(_rerender_one, again)):
                new = {m["id"]: m for m in new}
                for m in mics:
                    if m["recording"] == r["index"]:
                        m.update({k: new[m["id"]][k] for k in ("first_sample", "samples", "start")})
                        changed.append(m)
                for mm in new.values():                     # stems of copies were written again: remove
                    if mm["id"] not in {m["id"] for m in mics}:
                        os.remove(os.path.join(outdir, mm["file"]))
            prepare(changed)
        for m in mics:                                   # the delays follow the stems that moved
            if m["id"] in tracks and (m["clock"] in moved or ref["clock"] in moved):
                ch = moved.get(m["clock"], 0.0) - moved.get(ref["clock"], 0.0)
                tracks[m["id"]][0] = tracks[m["id"]][0] + ch
                tracks[m["id"]][2] = tracks[m["id"]][2] + ch

    log("directions")
    half = [m for m in mics if m["samples"] >= 0.5 * span]
    pairs = [(m, o) for i, m in enumerate(half) for o in half[i + 1:] if m["clock"] == o["clock"]]
    lags = {m["id"] + "_" + o["id"]: v for (m, o), v in zip(pairs, pmap(pair_lag, pairs))}

    log("hum")
    for m, h in zip(mics, pmap(_hum_one, mics)):
        m["hum"] = h

    # who talks: 20 ms frames, each microphone against its own quiet level at that time
    over = lambda m, k: np.nan_to_num(E[m["id"]], nan=0.0) > k * np.nan_to_num(floor[m["id"]], nan=np.inf)
    actf = {m["id"]: over(m, 4) for m in mics}
    talk = median_filter(actf[ref["id"]].astype(np.uint8), 5) > 0
    # sound the reference hardly hears (far back in the room) counts when two other recordings hear it well
    heard = {}
    for m in mics:
        if m["clock"] != ref["clock"]:
            loud = median_filter(over(m, 8).astype(np.uint8), 9) > 0
            heard[m["recording"]] = heard.get(m["recording"], False) | loud
    if heard:
        talk |= np.sum(list(heard.values()), axis=0) >= min(2, len(heard))
    # window levels relative to the reference, and the usual pattern while the reference hears speech
    f0 = np.minimum((np.arange(W) * GHOP) // FR, nfr - 1)
    f1 = np.minimum(f0 + GWIN // FR, nfr)

    def wmean(v):
        cs = np.concatenate([[0], np.cumsum(np.nan_to_num(v, nan=0.0), dtype=np.float64)])
        cn = np.concatenate([[0], np.cumsum(np.isfinite(v))])
        return (cs[f1] - cs[f0]) / np.maximum(cn[f1] - cn[f0], 1), (cn[f1] - cn[f0]) >= (f1 - f0) * 0.9

    lev, okw = {}, {}
    for m in mics:
        mu, okw[m["id"]] = wmean(E[m["id"]])
        fl = np.maximum(wmean(floor[m["id"]])[0], 1e-14)
        lev[m["id"]] = 10 * np.log10(np.maximum(mu - fl, 0.05 * fl))
    ract = wmean(actf[ref["id"]].astype(np.float32))[0]
    an = dict(tw=tw, act=act, talk=talk, ract=ract,
              **{"d_" + k: v[0] for k, v in tracks.items()}, **{"c_" + k: v[1] for k, v in tracks.items()},
              **{"r_" + k: v[2] for k, v in tracks.items()}, **{"q_" + k: v[3] for k, v in tracks.items()},
              **{"l_" + k: v for k, v in lev.items()}, **{"o_" + k: v for k, v in okw.items()},
              **{"p_" + k: v for k, v in lags.items()})
    np.savez(os.path.join(tmp, "analysis.npz"), **an)
    st["segments"] = make_segments(st, an)
    return st


# ----------------------------------------------------------------------------- stage 3: the mix

def factor_model(Phi, iters=14):
    """One sound heard by every microphone plus each microphone's own noise:
    Phi[f] ~ g g^H + diag(noise). Phi is (bins, mics, mics). Returns g (bins, mics) and noise."""
    F, M, _ = Phi.shape
    d = np.real(Phi[:, np.arange(M), np.arange(M)]).astype(np.float32) + 1e-24
    if M == 1:
        return np.sqrt(d).astype(np.complex64), 0.01 * d
    if M == 2:
        coh = np.minimum(np.abs(Phi[:, 1, 0]) / np.sqrt(d[:, 0] * d[:, 1]), 0.99)
        g = np.sqrt(coh[:, None] * d).astype(np.complex64)
        g[:, 1] *= np.exp(1j * np.angle(Phi[:, 1, 0]))
        return g, np.maximum((1 - coh)[:, None] * d, 0.01 * d)
    noise = 0.5 * d
    u = np.ones((F, M), np.complex64) / np.sqrt(M)
    for _ in range(iters):
        s = 1 / np.sqrt(noise)
        Pt = Phi * s[:, :, None] * s[:, None, :]
        for _ in range(3):
            u = np.matmul(Pt, u[:, :, None])[:, :, 0]
            u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-20
        lam = np.real(np.sum(np.conj(u) * np.matmul(Pt, u[:, :, None])[:, :, 0], axis=1))
        g = np.sqrt(noise) * u * np.sqrt(np.maximum(lam - 1, 0))[:, None]
        noise = np.maximum(d - np.abs(g) ** 2, 0.01 * d)
    return g.astype(np.complex64), noise.astype(np.float32)


def band_edges():
    """Third-octave bands over the bins: where each starts, the band of each bin, and a sample of
    up to 16 bins per band (enough to judge a band, and cheap) with where each band starts in it."""
    f = np.concatenate([[0, 100], 100 * 2 ** (np.arange(1, 24) / 3.0)])
    k = np.unique(np.minimum(np.round(f * NF / SR).astype(int), NF // 2 + 1))
    k = k[k < NF // 2 + 1]
    of = np.zeros(NF // 2 + 1, int)
    for i, s in enumerate(k):
        of[s:] = i
    sub, sub_edges = [], []
    for s, e in zip(k, np.append(k[1:], NF // 2 + 1)):
        sub_edges.append(len(sub))
        sub += list(np.unique(np.linspace(s, e - 1, min(16, e - s)).astype(int)))
    return k, of, np.array(sub), np.array(sub_edges)


class Combiner:
    """Adds the microphones of one block of frames, weighting each band by how clean each is now."""

    def __init__(self, ref):
        self.ref = ref
        self.held = None                      # (ids, g, noise) of the last block with clear speech
        self.edges, self.band_of, self.sub, self.sub_edges = band_edges()
        self.share = {}
        self.share_n = 0.0
        self.no_ref = 0

    def model(self, X, A, ids, talk, speaker):
        """The model for these frames. For the speaker, a block with little speech (or without the
        reference) borrows the last model made from clear speech."""
        h = self.held
        if speaker and h and set(ids) <= set(h[0]) and (talk < 0.08 or self.ref not in ids):
            col = [h[0].index(i) for i in ids]
            return h[1][:, col], h[2][:, col], (h[1][:, h[0].index(self.ref)] if self.ref in h[0] else None)
        full = A.all(1)                        # frames where every microphone is good, when there are enough
        if full.sum() >= max(0.15 * len(A), 24):
            X, A = X[full], A[full]
        Xz = (X * A[:, None, :]).transpose(1, 0, 2)                       # (bins, frames, mics)
        cnt = np.maximum(A.T.astype(np.float32) @ A.astype(np.float32), 1)
        Phi = np.matmul(Xz.transpose(0, 2, 1), np.conj(Xz)) / cnt         # E[x x^H]
        g, noise = factor_model(Phi)
        noise = uniform_filter1d(noise, 5, axis=0, mode="nearest")
        if speaker and talk >= 0.3 and self.ref in ids:
            self.held = (ids, g, noise)
        return g, noise, (g[:, ids.index(self.ref)] if speaker and self.ref in ids else None)

    def __call__(self, X, A, ids, talk, aud, out=True):
        """X: frames x bins x microphones; A: which frames of each microphone are good; ids: their names;
        talk, aud: per frame, does anyone talk, is it the audience. The audience gets its own model,
        and is given as its nearest microphone hears it. out=False only learns the model."""
        T, F, M = X.shape
        S = np.zeros((T, F), np.complex64)
        use = np.flatnonzero(A.mean(0) >= 0.25)
        if len(use) == 0:
            return S
        ids = [ids[i] for i in use]
        X, A = X[:, :, use], A[:, use]
        if aud.sum() < 47:                     # under a second: not enough to model
            aud = np.zeros(T, bool)
        for speaker, sel in ((True, ~aud), (False, aud)):
            if sel.any() and (out or speaker):
                tk = float((talk & sel).mean())
                g, noise, gref = self.model(X[sel], A[sel], ids, tk, speaker)
                if out:
                    S[sel] = self.apply(X[sel], A[sel].astype(np.float32), ids, g, noise, gref, tk if speaker else 0.0)
        return S

    def apply(self, Xu, Au, ids, g, noise, gref, talk):
        g2 = (np.abs(g) ** 2).astype(np.float32)
        q = g2 / noise                                                    # (bins, mics)
        if gref is None:                       # not the speaker, or the reference is not here: as the best one hears it
            gref = g[:, int(np.argmax(q.sum(0)))]
            self.no_ref += talk > 0
        # how far each microphone is, right now, from what the others agree on (judged on a sample of bins)
        sb = self.sub
        gs, ns, qs, Xs = g[sb], noise[sb], q[sb], Xu[:, sb]
        z = Xs * (np.conj(gs) / ns)[None] * Au[:, None, :]
        Z = z.sum(2)
        Q = Au @ qs.T                                                     # (frames, bins)
        den = Q[:, :, None] - qs[None] * Au[:, None, :]
        okd = den > 1e-6 * Q[:, :, None] + 1e-30
        den = np.where(okd, den, 1)
        r = Xs - gs[None] * ((Z[:, :, None] - z) / den)
        okd &= Au[:, None, :] > 0
        num = np.add.reduceat(np.where(okd, np.abs(r) ** 2, 0), self.sub_edges, axis=1)
        exp = np.add.reduceat(np.where(okd, ns[None] + g2[sb][None] / den, 0), self.sub_edges, axis=1)
        R = np.log((num + 1e-30) / (exp + 1e-30))
        R = np.exp(np.clip(uniform_filter1d(R, 7, axis=0, mode="nearest"), -3, 9)).astype(np.float32)
        # the weighted sum, as the reference microphone hears the talker
        w = Au[:, None, :] / (noise[None] * R[:, self.band_of, :])
        part = g2[None] * w
        den2 = part.sum(2)
        S = gref[None] * ((np.conj(g)[None] * w) * Xu).sum(2) / np.maximum(den2, 1e-30)
        S[den2 <= 1e-30] = 0
        lo, hi = int(300 * NF / SR), int(3400 * NF / SR)
        sh = (part[:, lo:hi] / np.maximum(den2[:, lo:hi, None], 1e-30)).mean((0, 1))
        for k, i in enumerate(ids):
            self.share[i] = self.share.get(i, 0.0) + float(sh[k]) * talk
        self.share_n += talk
        return S.astype(np.complex64)


def pimap(fn, items):
    """Like pmap, but hands the results over one by one as they are ready, in order."""
    items = list(items)
    if PROCS <= 1 or len(items) <= 1:
        for i in items:
            yield fn(i)
    else:
        with mp.get_context("fork").Pool(min(PROCS, len(items))) as pool:
            yield from pool.imap(fn, items, chunksize=1)


MIXG = 6              # model blocks mixed by one process at a time


def _mix_chunk(c0):
    """Mix blocks c0 .. c0+MIXG-1. Returns where its sound starts (padded samples) and the sound."""
    c = _CTX
    st, tw, talk, audf, nblocks, win = c["st"], c["tw"], c["talk"], c["audf"], c["nblocks"], c["win"]
    F, PAD, MG = NF // 2 + 1, NF - HOP, 2 * SR
    comb = Combiner(st["reference"])
    bl = range(c0, min(c0 + MIXG, nblocks))
    warm = 1 if c0 > 0 else 0                   # one block before, only to learn the model it would have held
    kb, k0, k1 = (c0 - warm) * HB, c0 * HB, (bl[-1] + 2) * HB
    TX, T = k1 - kb, k1 - k0
    na, nb = kb * HOP - PAD, (k1 - 1) * HOP + NF - PAD
    L = nb - na + 2 * MG
    use = [m for m in st["stems"] if m["first_sample"] < nb and m["first_sample"] + m["samples"] > na]
    uid = [m["id"] for m in use]
    X = np.zeros((TX, F, len(use)), np.complex64)
    A = np.zeros((TX, len(use)), bool)
    A0 = np.zeros((TX, len(use)), bool)
    kk = np.arange(TX) * HOP
    tfr = ((kb + np.arange(TX)) * HOP - PAD + NF / 2) / SR                # centre of each frame, seconds
    for i, m in enumerate(use):
        dfr = np.interp(tfr, tw, c["delay"][m["id"]]) * SR                # its delay at each frame, samples
        dint = int(round(float(np.median(dfr))))
        a0 = na - MG - m["first_sample"] + dint                           # whole samples of delay: read further on
        lo, hi = max(a0, 0), min(a0 + L, m["samples"])
        if hi <= lo:
            continue
        x = np.zeros(L, np.float32)
        good = np.zeros(L, bool)
        x[lo - a0:hi - a0] = c["stems"][m["id"]][lo:hi]
        good[lo - a0:hi - a0] = True
        if c["sos"][m["id"]] is not None:
            x = signal.sosfiltfilt(c["sos"][m["id"]], x).astype(np.float32)
        flag = np.zeros(L, bool)
        for s, e in c["bad"][m["id"]]:
            s, e = s - dint - (na - MG) - 240, e - dint - (na - MG) + 240
            if e > 0 and s < L:
                flag[max(s, 0):e] = True
        x, good, flag = x[MG:-MG], good[MG:-MG], flag[MG:-MG]
        Xi = sfft.rfft(sliding_window_view(x, NF)[::HOP] * win, axis=1)
        # the rest of the delay (a fraction of a sample, the talker moving) is a phase slope in each frame
        Xi *= np.exp(2j * np.pi * np.outer(dfr - dint, np.arange(F)) / NF).astype(np.complex64)
        X[:, :, i] = Xi
        cg = np.concatenate([[0], np.cumsum(good)])
        cf = np.concatenate([[0], np.cumsum(flag)])
        A0[:, i] = (cg[kk + NF] - cg[kk]) >= 0.9 * NF
        A[:, i] = A0[:, i] & ((cf[kk + NF] - cf[kk]) == 0)
    none = ~A.any(1)                            # every microphone flagged: damaged sound beats silence
    A[none] = A0[none]
    fi = np.clip(((kb + np.arange(TX)) * HOP - PAD + NF // 2) // 960, 0, len(talk) - 1)   # 20 ms frame of each frame
    off = k0 - kb
    if warm:
        comb(X[:2 * HB], A[:2 * HB], uid, talk[fi[:2 * HB]], audf[fi[:2 * HB]], out=False)
    Y = np.zeros((T, F), np.complex64)
    for b in bl:
        i0 = (b - c0) * HB
        j = slice(i0 + off, i0 + off + 2 * HB)
        S = comb(X[j], A[j], uid, talk[fi[j]], audf[fi[j]])
        wb = c["wb0"].copy()
        if b == 0:
            wb[:HB] = 1
        if b == nblocks - 1:
            wb[HB:] = 1
        Y[i0:i0 + 2 * HB] += wb[:, None] * S
    y = sfft.irfft(Y, n=NF, axis=1).astype(np.float32) * win
    buf = np.zeros((T - 1) * HOP + NF, np.float32)
    for p in range(4):
        fr = y[p::4]
        buf[p * HOP:p * HOP + fr.size] += fr.reshape(-1)
    return k0 * HOP, buf, comb.share, comb.share_n, comb.no_ref


def stage_mix(a, st, outdir, tmp):
    an = np.load(os.path.join(tmp, "analysis.npz"))
    tw, talk = an["tw"], an["talk"]
    N, mics, ref = st["samples"], st["stems"], st["reference"]
    PAD = NF - HOP
    nblocks = -(-(-(-(N + PAD) // HOP)) // HB)
    acc = np.zeros((nblocks + 1) * HB * HOP + NF, np.float32)
    delay = {}
    for m in mics:
        d = an["d_" + m["id"]] if m["id"] != ref else np.zeros(len(tw))
        g = np.isfinite(d)
        delay[m["id"]] = np.interp(tw, tw[g], d[g]) if g.any() else np.zeros(len(tw))
    _CTX.update(st=st, tw=tw, talk=talk, nblocks=nblocks, delay=delay,
                audf=seg_mask(st["segments"], "audience", len(talk), st["t0"], 0.0),
                win=np.sqrt(signal.get_window("hann", NF, fftbins=True)).astype(np.float32),
                wb0=signal.get_window("hann", 2 * HB, fftbins=True).astype(np.float32),
                stems={m["id"]: stem_map(os.path.join(outdir, m["file"])) for m in mics},
                sos={m["id"]: notch_sos(m["hum"]["lines"]) if m.get("hum") else None for m in mics},
                bad={m["id"]: [(int((s - st["t0"]) * SR), int((e - st["t0"]) * SR)) for s, e, _ in m["clipped"] + m["dropouts"]]
                     for m in mics})
    share, share_n, no_ref = {}, 0.0, 0
    starts = list(range(0, nblocks, MIXG))
    t_start = time.time()
    for i, (s, buf, sh, sn, nr) in enumerate(pimap(_mix_chunk, starts)):
        acc[s:s + len(buf)] += buf
        for k, v in sh.items():
            share[k] = share.get(k, 0.0) + v
        share_n, no_ref = share_n + sn, no_ref + nr
        if i % 20 == 19:
            done = (i + 1) / len(starts)
            log(f"   mix {100 * done:.0f}%  ({(time.time() - t_start) / done * (1 - done) / 60:.1f} min left)")
    for m in mics:
        m["share_of_mix"] = round(share.get(m["id"], 0.0) / max(share_n, 1e-9), 3)
    st["blocks_without_reference"] = int(no_ref)
    with open(os.path.join(tmp, "plain.f32"), "wb") as f:
        for s in range(0, N, 1 << 22):
            f.write((acc[s + PAD:s + PAD + min(1 << 22, N - s)] / 2.0).astype("<f4").tobytes())
    return st


# ----------------------------------------------------------------------------- noise gate

GF, GH = 2048, 512
GCH, GMG, GXF = 60 * SR - (60 * SR) % GH, 16 * SR, 2048      # a stretch, its margin either side, the crossfade


def _gate_bias(alpha, span):
    """How far the smoothed-minimum noise estimate reads under the true level, found on white noise."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(40 * SR).astype(np.float32)
    w = np.sqrt(signal.get_window("hann", GF, fftbins=True)).astype(np.float32)
    P = np.abs(sfft.rfft(sliding_window_view(x, GF)[::GH] * w, axis=1)[:, 8:200]) ** 2
    Ps = signal.lfilter([1 - alpha], [1, -alpha], P, axis=0)
    mn = minimum_filter1d(Ps, span, axis=0, mode="nearest")
    return float(P.mean() / mn[span:-span].mean())


def _gate_chunk(s):
    """One stretch of the noise gate, from sample s, with GXF extra samples for the crossfade."""
    c = _CTX
    x, gate_db, quiet, bias = c["gx"], c["gdb"], c["gquiet"], c["gbias"]
    N = len(x)
    alpha, span, dd = 0.85, 2 * int(2.5 * SR / GH) + 1, 0.96
    gmin = 10 ** (-gate_db / 20)
    w = np.sqrt(signal.get_window("hann", GF, fftbins=True)).astype(np.float32)
    K = int(15 * SR / GH)
    lo, hi = s - GMG, min(s + GCH, N) + GMG + GXF
    seg = np.zeros(hi - lo + GF, np.float32)
    a0, a1 = max(lo, 0), min(hi, N)
    seg[a0 - lo:a1 - lo] = x[a0:a1]
    seg = signal.sosfiltfilt(signal.butter(2, c["glow"], "highpass", fs=SR, output="sos"), seg).astype(np.float32)
    X = sfft.rfft(sliding_window_view(seg, GF)[::GH] * w, axis=1)
    if gate_db > 0:
        P = np.abs(X) ** 2
        Nn = 0.5 * bias * minimum_filter1d(signal.lfilter([1 - alpha], [1, -alpha], P, axis=0), span, axis=0, mode="nearest")
        if quiet is not None and len(quiet):
            T = len(P)
            fi = (lo + np.arange(T) * GH + GF // 2) // 960
            qm = (fi >= 0) & (fi < len(quiet)) & quiet[np.clip(fi, 0, len(quiet) - 1)]
            cq = np.concatenate([[0], np.cumsum(qm)])
            cP = np.concatenate([np.zeros((1, P.shape[1])), np.cumsum(P * qm[:, None], axis=0, dtype=np.float64)])
            ia, ib = np.clip(np.arange(T) - K, 0, T), np.clip(np.arange(T) + K + 1, 0, T)
            cnt = cq[ib] - cq[ia]
            Nn = np.where(cnt[:, None] >= 40, (cP[ib] - cP[ia]) / np.maximum(cnt, 1)[:, None], Nn)
        Nn = Nn + 1e-20
        Gn = np.empty_like(P)
        prev = np.zeros(P.shape[1], np.float32)
        for t in range(P.shape[0]):
            gam = P[t] / Nn[t]
            xi = dd * prev + (1 - dd) * np.maximum(gam - 1, 0)
            g = np.maximum(xi / (1 + xi), gmin)
            Gn[t] = g
            prev = g * g * gam
        X *= Gn
    y = sfft.irfft(X, n=GF, axis=1).astype(np.float32) * w
    o = np.zeros((len(y) - 1) * GH + GF, np.float32)
    for p in range(4):
        fr = y[p::4]
        o[p * GH:p * GH + fr.size] += fr.reshape(-1)
    return o[GMG:GMG + (min(s + GCH, N) - s) + GXF] / 2.0


def denoise(x, gate_db, quiet=None, lowcut=70.0):
    """Turn steady noise down by at most gate_db, after a low cut. The noise level in each bin is
    its average over the pauses within 15 s either side (quiet: per 20 ms, nobody talks); where
    there are no pauses, half the lowest smoothed level within 2.5 s, which errs toward doing less.
    The gain follows the speech-to-noise ratio (Wiener, decision directed)."""
    N = len(x)
    _CTX.update(gx=x, gdb=gate_db, gquiet=quiet, glow=lowcut,
                gbias=_gate_bias(0.85, 2 * int(2.5 * SR / GH) + 1) if gate_db > 0 else 1.0)
    tail = None
    starts = list(range(0, N, GCH))
    out = np.empty(N, np.float32)
    for s, o in zip(starts, pimap(_gate_chunk, starts)):
        k = min(s + GCH, N) - s
        if tail is not None:
            ramp = np.linspace(0, 1, GXF, dtype=np.float32)[:min(GXF, k, len(tail))]
            o[:len(ramp)] = o[:len(ramp)] * ramp + tail[:len(ramp)] * (1 - ramp)
        out[s:s + k] = o[:k]
        tail = o[k:k + GXF]
    return out


# ----------------------------------------------------------------------------- measures

def frame_levels(x):
    """Power per 20 ms (100-8000 Hz) and per 10 ms (500-4000 Hz), plus the peak."""
    s1 = signal.butter(4, [100, 8000], "bandpass", fs=SR, output="sos")
    s2 = signal.butter(4, [500, 4000], "bandpass", fs=SR, output="sos")
    z1, z2 = np.zeros((s1.shape[0], 2)), np.zeros((s2.shape[0], 2))
    E, D, peak = [], [], 0.0
    CH = 960 * 4096
    for s in range(0, len(x) - 959, CH):
        seg = np.asarray(x[s:s + CH], np.float64)
        seg = seg[:len(seg) // 960 * 960]
        peak = max(peak, float(np.abs(seg).max()))
        y, z1 = signal.sosfilt(s1, seg, zi=z1)
        E.append((y.reshape(-1, 960) ** 2).mean(1))
        y, z2 = signal.sosfilt(s2, seg, zi=z2)
        D.append((y.reshape(-1, 480) ** 2).mean(1))
    return np.concatenate(E), np.concatenate(D), peak


def hold_peaks(xs, top):
    """One gain curve (1 = untouched) for all of xs that keeps every one of them under top. It is slow, so that
    a loud passage is turned down as a whole and not peak by peak: it starts down 0.8 s before a peak, is steady
    for 0.4 s either side of it and back 0.8 s after. Also returns how long and how far it turned the sound down."""
    n, B, K = len(xs[0]), 48, 400                         # blocks of 1 ms
    k = -(-n // B)
    need = np.ones(k)
    for x in xs:
        for s in range(0, k, 1 << 16):
            part = np.abs(np.asarray(x[s * B:(s + (1 << 16)) * B]))
            part = np.pad(part, (0, -len(part) % B)).reshape(-1, B).max(1)
            need[s:s + len(part)] = np.minimum(need[s:s + len(part)], top / np.maximum(part, top))
    # lowest need within reach, then its running mean: never above the need of the block itself
    low = minimum_filter1d(need, 2 * K + 3, mode="nearest")
    curve = np.where(minimum_filter1d(low, 2 * K + 3, mode="nearest") < 1, uniform_filter1d(low, 2 * K + 1, mode="nearest"), 1.0)
    full = np.interp(np.arange(n), np.arange(k) * B + (B - 1) / 2, curve).astype(np.float32)
    return full, {"seconds": round(float((curve < 0.99).sum() * B / SR), 1), "most_db": round(float(20 * np.log10(need.min())), 1)}


def decay_time(e10):
    """A stand-in for reverberation time: how long the level takes to fall 60 dB after speech stops,
    from the steepest tenth of the steady 100 ms decays found. None when too few decays can be measured."""
    L = 10 * np.log10(np.asarray(e10, np.float64) + 1e-14)
    floor = np.percentile(L, 10)
    w = 10
    t = (np.arange(w) - (w - 1) / 2) * 0.01
    V = sliding_window_view(L, w)
    slope = V @ t / (t ** 2).sum()
    res = V - V.mean(1, keepdims=True) - slope[:, None] * t[None]
    ok = ((V[:, 0] - floor > 20) & (V[:, -1] - floor > 3) & (slope * (w - 1) * 0.01 < -6)
          & (np.sqrt((res ** 2).mean(1)) < 3.0))
    if ok.sum() < 20:
        return None
    return round(float(60.0 / -np.percentile(slope[ok], 10)), 3)


def seg_mask(segs, who, nfr, t0, trim=0.1):
    m = np.zeros(nfr, bool)
    for s in segs:
        if s["who"] == who and s["end"] - s["start"] > 2 * trim + 0.04:
            m[int((s["start"] - t0 + trim) / 0.02):int((s["end"] - t0 - trim) / 0.02)] = True
    return m


def db(p):
    return round(float(10 * np.log10(p + 1e-14)), 1)


# ----------------------------------------------------------------------------- segments

def change_points(l, cin, cout):
    """The likeliest run of two states, given per window how much likelier the second one is (log),
    and what it costs to enter and to leave it. Returns where the second one holds."""
    T = len(l)
    back = np.zeros((T, 2), bool)
    s0, s1 = 0.0, -cin
    for t in range(T):
        back[t] = s1 - cout > s0, s1 >= s0 - cin
        s0, s1 = max(s0, s1 - cout), max(s0 - cin, s1) + l[t]
    z = np.zeros(T, bool)
    k = s1 > s0
    for t in range(T - 1, -1, -1):
        z[t] = k
        k = back[t, int(k)]
    return z


def other_place(st, an, others, active):
    """Windows in which the sound comes from somewhere else than the speaker. Nothing is assumed about where
    microphones, cameras or seats are: the usual place is learned from the event, as the one most
    of the speech comes from. Three kinds of evidence: the lag between microphones of one recorder (direction),
    the lag of the other recorders against the reference, and who gains level against the rest.
    For each, one histogram is learned for the speaker and one for everything else, in turns with the
    decision which window is which. It starts from the windows that fit the usual pattern worst.
    Returns the windows and a summary, or None where no recorder can tell directions well enough."""
    W = len(active)
    byid = {m["id"]: m for m in others}
    evid = []                                            # (weight, values) of each measurement
    squash = lambda v, step: np.arcsinh((v - np.nanmedian(v[active])) / step)   # fine near the usual value, coarse far off
    enough = lambda v: np.isfinite(v[active]).sum() >= 100
    rec = {}
    for key in an:
        if key.startswith("p_"):
            a, b = key[2:].split("_")
            v = an[key]
            # two microphones in one spot hear every direction at the same time: nothing to learn there
            if a in byid and b in byid and enough(v) and np.nanmean(np.abs(v[np.isfinite(v)]) < 1.5 / (ASR * GUP)) < 0.9:
                rec.setdefault(byid[a]["clock"], []).append((a, b, squash(v, 3e-5)))
    if not rec:
        return None
    for ps in rec.values():                              # n microphones give n-1 independent lags, however many pairs
        n = len({i for a, b, _ in ps for i in (a, b)})
        evid += [("direction", (n - 1) / len(ps), v) for _, _, v in ps]
    ref = st["reference"]
    rclock = next(m["clock"] for m in st["stems"] if m["id"] == ref)
    far = []
    for m in others:
        i = m["id"]
        if m["clock"] != rclock and "r_" + i in an:
            v = np.where(an["q_" + i] > 0.25 * max(m.get("gcc_peak", 0), 1e-6), an["r_" + i], np.nan)
            if enough(v):
                far.append(squash(v, 3e-4))
    evid += [("distance", 1 / len(far), v) for v in far]
    lev = np.array([np.where(an["o_" + m["id"]] & active, an["l_" + m["id"]], np.nan) for m in others])
    lev = lev[[enough(v) for v in lev]]
    if len(lev) >= 3:
        lev = lev - np.nanmedian(lev, axis=1)[:, None]
        with np.errstate(all="ignore"):
            lev = lev - np.nanmedian(np.where(np.isfinite(lev).any(0), lev, 0.0), axis=0)
        evid += [("level", 1 / len(lev), v) for v in lev]

    nb, grids = 80, []
    for kind, weight, v in evid:                         # every value as a cell of its histogram
        f = np.isfinite(v)
        lo, hi = np.percentile(v[f], [0.05, 99.95])
        pad = 0.05 * (hi - lo) + 1e-3
        cell = np.clip(((np.where(f, v, lo) - lo + pad) / (hi - lo + 2 * pad) * nb).astype(int), 0, nb - 1)
        grids.append((kind, weight, f, cell))

    def judge(usual, other):
        """log of how much likelier each window is for the other places, per kind of evidence"""
        out = {}
        for kind, weight, f, cell in grids:
            def hist(sel, sm):
                h = gaussian_filter1d(np.bincount(cell[sel & f], minlength=nb).astype(float), sm, mode="nearest")
                return h / max(h.sum(), 1e-9)
            p = 0.95 * hist(usual, 1.5) + 0.05 / nb
            o = 0.5 * p + 0.5 / nb if other is None else 0.7 * hist(other, 2.5) + 0.2 * p + 0.1 / nb
            out[kind] = out.get(kind, 0.0) + weight * np.where(f & active, np.log(o / p)[cell], 0.0)
        return out

    at = np.flatnonzero(active)

    def split(z, l):
        """The windows of the audience, and those that teach where the speaker stands. A question is shorter
        than a minute; who talks longer before the speaker is heard again is not asking one. That is either
        somebody who has the floor at another spot (a host, or the speaker), and then that spot is a usual one
        too; or people in the seats before and after the event, and then it must not pass for a speaker's.
        The second kind fits the audience's places (l, the evidence) at least half as well as the questions do."""
        zi, li = z[at], l[at]
        teach, runs = ~zi, list(zip(*runs_of(zi, int(60 * ASR / GHOP))))
        for i, j in runs:
            zi[i:j] = False
        asks = li[zi].mean() if zi.any() else 0.0
        for i, j in runs:
            teach[i:j] = li[i:j].mean() < 0.5 * asks
        aud, usual = np.zeros(W, bool), np.zeros(W, bool)
        aud[at], usual[at] = zi, teach
        return aud, usual

    odd = sum(judge(active, None).values())
    k3 = np.ones(3)
    odd = np.convolve(odd, k3, "same") / np.maximum(np.convolve(active.astype(float), k3, "same"), 1)
    mid = np.median(odd[active])
    z, usual = split(odd > mid + 3 * 1.4826 * np.median(np.abs(odd[active] - mid)), odd)
    for _ in range(15):
        if z.sum() < 10:
            return None
        ev = judge(usual, z)
        # windows overlap by half, so each counts half. Somebody else starts about once a minute and
        # goes on for some seconds: log(120) to enter, log(10) to leave
        l = 0.5 * sum(ev.values())
        new, usual = split(change_points(l, 4.8, 2.3), l)
        same = (new == z).all()
        z = new
        if same:
            break
    # a stretch that fits less than half as well as they do on average is the speaker, a step aside
    zi, li = z[at], l[at]
    asks = li[zi].mean() if zi.any() else 0.0
    for i, j in zip(*runs_of(zi, 1)):
        if li[i:j].mean() < 0.5 * asks:
            z[at[i:j]] = False
    if z.sum() < 10:
        return None
    apart = float(ev["direction"][z].mean() - ev["direction"][usual].mean())
    about = {"directions_apart": round(apart, 2), "share_of_speech": round(float(z.sum() / active.sum()), 3),
             "recorders_that_tell_direction": len(rec)}
    # the direction itself must tell the two apart, and the speaker is who talks most
    return (z if apart >= 1.0 and z.sum() < 0.5 * active.sum() else None), about


def make_segments(st, an):
    """Speaker, audience or nobody. The audience is told apart by where the sound comes from
    (other_place), and by a microphone that hears the sound earlier and louder, against the reference,
    than it hears the speaker. Only microphones that cover half of the event or more are asked: of a
    short clip nobody knows how it hears the speaker."""
    tw, talk, ract = an["tw"], an["talk"], an["ract"]
    ref, t0 = st["reference"], st["t0"]
    W = len(tw)
    span = max(m["samples"] for m in st["stems"])
    others = [m for m in st["stems"] if "l_" + m["id"] in an and m["samples"] >= 0.5 * span]
    usual = ract > 0.5
    # each microphone's level against its own usual speech level, then against the middle of them all:
    # what is left is who gained when the sound came from somewhere else
    dev = np.full((len(others), W), np.nan)
    shift = np.full((len(others), W), np.nan)           # arrival against the reference, less the usual
    for k, m in enumerate(others):
        i = m["id"]
        base = usual & an["o_" + i]
        if base.sum() < 10:
            continue
        dev[k] = np.where(an["o_" + i], an["l_" + i] - np.median(an["l_" + i][base]), np.nan)
        if i != ref and "d_" + i in an:
            g = base & (an["c_" + i] > 0)
            heard = an["q_" + i] > 0.25 * max(m.get("gcc_peak", 0), 1e-6)
            if g.sum() >= 10:
                shift[k] = np.where(heard, an["r_" + i] - np.median(an["d_" + i][g]), np.nan)
    have = np.isfinite(dev).sum(0) >= 2
    aud = np.zeros(W, bool)
    near = np.full(W, -1)
    kref = next((k for k, m in enumerate(others) if m["id"] == ref), -1)
    for w in np.flatnonzero(have):
        d = dev[:, w] - np.nanmedian(dev[:, w])
        k = int(np.nanargmax(d))
        if d[k] < 6:
            continue
        if k != kref:                                   # it must also arrive earlier there than the speaker does
            early, unclear = shift[k, w] <= -0.0005, not np.isfinite(shift[k, w])
        else:                                           # the reference itself is nearest: the others hear it later
            s = shift[:, w][np.isfinite(shift[:, w])]
            early, unclear = len(s) > 0 and np.median(s) >= 0.0005, len(s) == 0
        if early or (unclear and d[k] >= 10):
            aud[w], near[w] = True, k
    # In a room where every microphone is far from the seats none gains that much. Then the place
    # tells: two other recordings hear the sound much earlier (5 ms, a step of under two metres)
    # than they hear the speaker, and the reference hears it worse than they do (2 dB).
    far = [k for k, m in enumerate(others) if kref >= 0 and m["clock"] != others[kref]["clock"]]
    if far:
        recs = sorted({others[k]["recording"] for k in far})
        early = np.zeros((len(recs), W), bool)
        for k in far:
            early[recs.index(others[k]["recording"])] |= np.nan_to_num(shift[k], nan=0.0) <= -0.005
        fin = np.isfinite(dev[far]).any(0) & np.isfinite(dev[kref])
        worse = np.zeros(W, bool)
        worse[fin] = np.nanmedian(dev[far][:, fin], axis=0) - dev[kref, fin] >= 2.0
        for w in np.flatnonzero((early.sum(0) >= min(2, len(recs))) & worse & have & ~aud):
            aud[w], near[w] = True, far[int(np.nanargmin(shift[far, w]))]
    aud = median_filter(aud.astype(np.uint8), 3) > 0
    ct = np.concatenate([[0], np.cumsum(talk)])
    f0 = np.minimum((np.arange(W) * GHOP) // FR, len(talk) - 1)
    f1 = np.minimum(f0 + GWIN // FR, len(talk))
    found = other_place(st, an, others, (ct[f1] - ct[f0]) > 0.3 * np.maximum(f1 - f0, 1))
    st["places"] = found[1] if found else None
    if found and found[0] is not None:
        for w in np.flatnonzero(found[0] & ~aud):
            aud[w] = True
            near[w] = int(np.nanargmax(dev[:, w])) if np.isfinite(dev[:, w]).any() else -1
    # talk runs from the 20 ms frames: close gaps under 0.5 s, drop bursts under 0.2 s
    s, e = runs_of(~talk, 1)
    tk = talk.copy()
    for i, j in zip(s, e):
        if j - i < 25 and i > 0 and j < len(tk):
            tk[i:j] = True
    s, e = runs_of(tk, 10)
    segs, cur = [], 0.0
    end = st["samples"] / SR

    def add(a_, b_, who, k=-1):
        if b_ - a_ <= 0:
            return
        if segs and segs[-1]["who"] == who and abs(segs[-1]["end"] - (t0 + a_)) < 1e-6 and segs[-1].get("k", -1) == k:
            segs[-1]["end"] = round(t0 + b_, 3)
        else:
            segs.append({"start": round(t0 + a_, 3), "end": round(t0 + b_, 3), "who": who, "k": k})

    for i, j in zip(s, e):
        a_, b_ = i * 0.02, j * 0.02
        add(cur, a_, "nobody")
        ws = np.flatnonzero((tw >= a_ - 0.26) & (tw <= b_ + 0.26))
        if len(ws) == 0 or not aud[ws].any():
            add(a_, b_, "speaker")
        else:
            lab = aud[ws].copy()
            rs, re_ = runs_of(lab, 1)                  # audience needs 1.5 s; shorter is the speaker
            for u, v in zip(rs, re_):
                if v - u < 3 and v - u < len(lab):
                    lab[u:v] = False
            rs, re_ = runs_of(~lab, 1)
            for u, v in zip(rs, re_):
                if v - u < 3 and u > 0 and v < len(lab):
                    lab[u:v] = True
            edges = [a_] + [float(np.clip((tw[ws[u]] + tw[ws[u - 1]]) / 2, a_, b_)) for u in range(1, len(ws)) if lab[u] != lab[u - 1]] + [b_]
            flips = [lab[0]] + [lab[u] for u in range(1, len(ws)) if lab[u] != lab[u - 1]]
            for (p, q), isaud in zip(zip(edges[:-1], edges[1:]), flips):
                if isaud:
                    sel = ws[(tw[ws] >= p - 0.26) & (tw[ws] <= q + 0.26) & (near[ws] >= 0)]
                    k = int(np.bincount(near[sel]).argmax()) if len(sel) else -1
                    add(p, q, "audience", k)
                else:
                    add(p, q, "speaker")
        cur = b_
    add(cur, end, "nobody")
    for sg in segs:
        k = sg.pop("k")
        if sg["who"] == "audience" and k >= 0:
            sg["nearest"] = others[k]["id"]
    return segs


# ----------------------------------------------------------------------------- finish

def clean_json(o):
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump(path, o):
    with open(path, "w") as f:
        json.dump(clean_json(o), f, indent=1)


def stage_finish(a, st, outdir, tmp):
    an = np.load(os.path.join(tmp, "analysis.npz"))
    tw = an["tw"]
    N, t0, mics = st["samples"], st["t0"], st["stems"]
    ref = next(m for m in mics if m["id"] == st["reference"])
    plain = np.memmap(os.path.join(tmp, "plain.f32"), np.float32, "r", shape=(N,))
    segs = st["segments"]
    nfr = N // 960
    quiet = np.zeros(nfr, bool)                # pauses, less the quarter second in which the room dies away
    for s in segs:
        if s["who"] == "nobody":
            quiet[int((s["start"] - t0 + 0.25) / 0.02):max(int((s["end"] - t0 - 0.06) / 0.02), 0)] = True
    log("noise gate")
    gated = denoise(plain, a.gate_db, quiet)
    plain_hp = denoise(plain, 0.0) if a.plain or a.room else None
    tot = {w: round(sum(s["end"] - s["start"] for s in segs if s["who"] == w), 1) for w in ("speaker", "audience", "nobody")}

    # delays
    rd = lambda v, k=3: [None if not np.isfinite(x) else round(float(x), k) for x in v]
    dl = {"version": 1, "t0": t0, "reference": ref["id"], "reference_stem": ref["file"],
          "times": rd(t0 + tw, 3),
          "meaning": "delay_ms > 0: the sound reaches this microphone later than the reference microphone. "
                     "delay_ms follows the talker smoothly; now_ms is the strongest arrival in that second "
                     "(null when unclear). Between microphones of one recorder (same_clock_as_reference) the "
                     "delay is the true difference in arrival time. Between recorders the timeline was itself "
                     "lined up on sound, so only changes of the delay mean something, not its size.",
          "clock_trims": st["trims"], "mics": []}
    for m in mics:
        if m is ref:
            continue
        i = m["id"]
        q = an["q_" + i]
        now = np.where(q > 0.25 * max(m.get("gcc_peak", 0), 1e-6), an["r_" + i] * 1e3, np.nan)
        dl["mics"].append({"id": i, "stem": m["file"], "same_clock_as_reference": m["clock"] == ref["clock"],
                           "delay_ms": rd(an["d_" + i] * 1e3), "confidence": rd(an["c_" + i], 2), "now_ms": rd(now)})
    dump(os.path.join(outdir, "delays.json"), dl)

    log("measures")
    nfr = N // 960
    sp, no = seg_mask(segs, "speaker", nfr, t0), seg_mask(segs, "nobody", nfr, t0)
    rx = stem_map(os.path.join(outdir, ref["file"]))

    def measure(x, first=0):
        E, D, peak = frame_levels(x)
        f0 = first // 960
        k = min(len(E), nfr - f0)
        s_, n_ = sp[f0:f0 + k], no[f0:f0 + k]
        out = {"speech_db": db(E[:k][s_].mean()) if s_.any() else None,
               "pauses_db": db(E[:k][n_].mean()) if n_.any() else None, "peak": round(peak, 4),
               "decay_s": decay_time(D)}
        out["speech_over_pauses_db"] = round(out["speech_db"] - out["pauses_db"], 1) if s_.any() and n_.any() else None
        hum = find_hum(line_spectrum(x))
        out["hum_db"] = hum["level_db"] if hum else None
        out["hum_lines"] = len(hum["lines"]) if hum else 0
        out["clipped_samples"] = int(sum(n for _, _, n in find_clipping(x, False)[0]))
        return out, E

    m_ref, E_ref = measure(rx, ref["first_sample"])
    m_ref["clipped_samples"] = ref["clipped_samples"]
    m_mix, E_mix = measure(gated)
    m_plain = measure(plain_hp)[0] if a.plain else None
    room = plain_hp - gated if a.room else None  # what the noise gate took out, before any levelling
    if not a.plain:
        plain_hp = None

    # the audience is far from the microphones: each audience stretch gets one fixed gain that
    # brings it to the speaker's level (within limits), and the gain is listed
    if not a.no_level and m_mix["speech_db"] is not None:
        for s in segs:
            if s["who"] == "audience":
                i, j = int((s["start"] - t0) / 0.02), int((s["end"] - t0) / 0.02)
                if j - i < 10:
                    continue
                g = float(np.clip(m_mix["speech_db"] - db(E_mix[i:j].mean()), -6.0, 20.0))
                s["gain_db"] = round(g, 1)
                for x in (gated, plain_hp):
                    if x is not None:
                        ia, ib = int((s["start"] - t0) * SR), min(int((s["end"] - t0) * SR), N)
                        r = 0.5 - 0.5 * np.cos(np.pi * np.arange(2400) / 2400)
                        env = np.full(ib - ia, 10 ** (g / 20), np.float32)
                        env[:2400] = 1 + (env[0] - 1) * r
                        env[-2400:] = 1 + (env[-1] - 1) * r[::-1]
                        x[ia:ib] = np.asarray(x[ia:ib]) * env
    dump(os.path.join(outdir, "segments.json"),
         {"version": 1, "t0": t0, "times": "event time in seconds", "totals_s": tot,
          "how": "talk = a microphone's speech band rises over its own quiet level at that time. audience = "
                 "the sound comes from somewhere else than most of the speech does, for less than a minute: judged by "
                 "the direction (arrival at the microphones of one recorder), the arrival at the other recorders, and "
                 "the levels, all against what is usual in this event (places, in stems.json, says how well that worked; "
                 "null: no recorder here can tell directions). Also audience: some microphone gains 6 dB against the "
                 "others and the sound reaches it earlier; or two other recordings hear the sound 5 ms or more earlier "
                 "than they hear the speaker while the reference hears it worse. nearest = the microphone "
                 "that gained most, or heard it earliest. Only microphones covering half the event are asked. "
                 "Applause, a host away from the speaker's place and other noise from the room count as audience. Who talks "
                 "from elsewhere for over a minute counts as speaker. Most stretches under 1.5 s stay with "
                 "the speaker. gain_db = the fixed gain that stretch was given in mix.wav.",
          "segments": segs})

    # repairs: flagged stretches of any microphone, and whether another one was intact there
    repairs = []
    for m in mics:
        for kind, lst in (("clipped", m["clipped"]), ("dropout", m["dropouts"])):
            for s, e, n in lst:
                others = [o for o in mics if o is not m and o["start"] <= s and o["start"] + o["samples"] / SR >= e
                          and not any(s2 < e + 0.1 and e2 > s - 0.1 for s2, e2, _ in o["clipped"] + o["dropouts"])]
                repairs.append({"start": s, "end": e, "stem": m["file"], "what": kind, "samples": n,
                                "filled_from": [o["id"] for o in others], "repaired": bool(others)})
    repairs.sort(key=lambda r: r["start"])
    # clipped samples that reach the mix: the reference's, where no other microphone was intact
    m_mix["clipped_samples"] += sum(r["samples"] for r in repairs
                                    if r["what"] == "clipped" and r["stem"] == ref["file"] and not r["repaired"])

    # output level: one fixed gain that brings speech to about -20 dB, and the few moments that would then
    # pass -1 dB (applause, a knock on a microphone) turned down on their own
    gain = float(10 ** ((-20.0 - (m_mix["speech_db"] if m_mix["speech_db"] is not None else -20.0)) / 20))
    outs = [x for x in (gated, plain_hp, room) if x is not None]
    turn, held = hold_peaks(outs, 0.89 / gain)
    for x in outs:
        x *= turn
    del turn
    for name, x in (("mix.wav", gated),) + ((("mix_plain.wav", plain_hp),) if a.plain else ()) + ((("room.wav", room),) if a.room else ()):
        o = WavOut(os.path.join(outdir, name), kind="s24")
        for s in range(0, N, 1 << 22):
            o.write(x[s:s + (1 << 22)] * gain)
        o.close()

    # A/B clips: best single microphone, then the mix, matched in level
    os.makedirs(os.path.join(outdir, "ab"), exist_ok=True)
    for old in os.listdir(os.path.join(outdir, "ab")):              # clips of an earlier run
        if re.fullmatch(r"ab\d+_at_\d+s_(single|mix|single_then_mix)\.wav", old):
            os.remove(os.path.join(outdir, "ab", old))
    L = 20 * SR
    spots = []
    speak = sorted((s for s in segs if s["who"] == "speaker"), key=lambda s: s["start"])
    tsp = np.cumsum([s["end"] - s["start"] for s in speak]) if speak else []
    for frac, why in ((0.25, "a quarter into the talk"), (0.6, "later in the talk")):
        if len(tsp):
            k = int(np.searchsorted(tsp, frac * tsp[-1]))
            spots.append((speak[k]["start"] + frac * tsp[-1] - (tsp[k - 1] if k else 0.0) - t0, why))
    rp = [r for r in repairs if r["stem"] == ref["file"] and r["repaired"]]
    au = sorted((s for s in segs if s["who"] == "audience"), key=lambda s: s["start"] - s["end"])
    if rp:
        spots.append((max(rp, key=lambda r: r["samples"])["start"] - t0 - 8, "around the largest repair"))
    elif au:
        spots.append((au[0]["start"] - t0 - 6, "around the longest audience stretch"))
    elif len(tsp):
        spots.append((speak[int(np.searchsorted(tsp, 0.85 * tsp[-1]))]["start"] - t0, "near the end"))
    ab = []
    lo, hi = ref["first_sample"], ref["first_sample"] + ref["samples"]
    for k, (t, why) in enumerate(spots[:a.ab]):
        s = int(np.clip(t * SR, lo, max(hi - L, lo)))
        y = np.asarray(gated[s:s + L]) * gain
        x = np.asarray(rx[s - lo:s - lo + len(y)])
        x = x * min(np.sqrt((y ** 2).mean() / ((x ** 2).mean() + 1e-20)), 0.98 / (np.abs(x).max() + 1e-9))
        name = f"ab{k + 1}_at_{int(t0 + s / SR):05d}s"
        for suffix, parts in (("_single_then_mix", [x, np.zeros(SR // 2, np.float32), y]), ("_single", [x]), ("_mix", [y])):
            o = WavOut(os.path.join(outdir, "ab", name + suffix + ".wav"), kind="s16")
            for p in parts:
                o.write(p)
            o.close()
        ab.append({"file": "ab/" + name + "_single_then_mix.wav", "start": round(t0 + s / SR, 2), "why": why})

    st["ab"] = ab
    rep = {"version": 1, "event": st["event"], "length_s": round(N / SR, 1), "reference": ref["file"],
           "best_single_microphone": m_ref, "mix": m_mix, "mix_before_gate": m_plain,
           "gain_db": round(20 * np.log10(gain), 1), "peaks_turned_down": held, "gate_db": a.gate_db, "segments_s": tot,
           "repairs": repairs, "clock_trims": st["trims"], "ab": ab,
           "microphones": [{k: m.get(k) for k in ("id", "file", "source", "channel", "clock", "start", "samples",
                                                  "speech_over_pauses_db", "clipped_samples", "share_of_mix", "gcc_peak")}
                           | {"hum_db": m["hum"]["level_db"] if m.get("hum") else None,
                              "dropouts": len(m["dropouts"]), "clipped_stretches": len(m["clipped"])} for m in mics],
           "copies": st["copies"], "left_out": st["left_out"]}
    dump(os.path.join(outdir, "report.json"), rep)
    write_report(os.path.join(outdir, "report.md"), rep, st)
    for r in st["recordings"]:
        r.pop("raw", None)
    dump(os.path.join(outdir, "stems.json"), st)
    return rep


def write_report(path, rep, st):
    f = lambda v, u="": "n/a" if v is None else f"{v}{u}"
    a, b = rep["best_single_microphone"], rep["mix"]
    L = ["# evmix report", "",
         f"Length {rep['length_s']} s. Reference (best single) microphone: `{rep['reference']}`.",
         f"Speaker {rep['segments_s']['speaker']} s, audience {rep['segments_s']['audience']} s, nobody {rep['segments_s']['nobody']} s.",
         "", "| Measure | Best single microphone | Mix |", "|---|---|---|",
         f"| Speech level over pauses | {f(a['speech_over_pauses_db'], ' dB')} | {f(b['speech_over_pauses_db'], ' dB')} |",
         f"| Level in pauses | {f(a['pauses_db'], ' dB')} | {f(b['pauses_db'], ' dB')} (before the fixed gain of {rep['gain_db']} dB) |",
         f"| Mains hum (sum of steady lines) | {f(a['hum_db'], ' dB')} ({a['hum_lines']} lines) | {f(b['hum_db'], ' dB')} ({b['hum_lines']} lines) |",
         f"| Decay after speech stops (60 dB) | {f(a['decay_s'], ' s')} | {f(b['decay_s'], ' s')} |",
         f"| Clipped samples | {a['clipped_samples']} | {b['clipped_samples']} |", ""]
    if rep["mix_before_gate"]:
        c = rep["mix_before_gate"]
        L += [f"Before the noise gate the mix measures: speech over pauses {f(c['speech_over_pauses_db'], ' dB')}, "
              f"hum {f(c['hum_db'], ' dB')}, decay {f(c['decay_s'], ' s')}.", ""]
    h = rep["peaks_turned_down"]
    if h["seconds"]:
        L += [f"Peaks over -1 dB after the fixed gain were turned down: {h['seconds']} s in all, by {-h['most_db']} dB at most.", ""]
    L += ["Levels are dB relative to full scale, 100 to 8000 Hz. Hum is what stands out as steady lines at "
          "multiples of the mains frequency. The decay figure is a stand-in for reverberation: lower is drier.", "",
          "## Microphones", "", "| id | stem | speech over pauses | hum | clipped samples | dropouts | share of the mix |", "|---|---|---|---|---|---|---|"]
    for m in rep["microphones"]:
        L.append(f"| {m['id']} | `{m['file']}` | {m['speech_over_pauses_db']} dB | {f(m['hum_db'], ' dB')} | "
                 f"{m['clipped_samples']} | {m['dropouts']} | {f(m['share_of_mix'])} |")
    L += ["", "## Repairs", ""]
    if rep["repairs"]:
        done = [r for r in rep["repairs"] if r["repaired"]]
        L.append(f"{len(rep['repairs'])} flagged stretches; {len(done)} had another microphone intact and were filled from it. "
                 "Nothing was generated. Times are event time in seconds.")
        L += ["", "| from | to | stem | what | filled from |", "|---|---|---|---|---|"]
        for r in rep["repairs"][:400]:
            L.append(f"| {r['start']:.3f} | {r['end']:.3f} | `{r['stem']}` | {r['what']} | "
                     f"{', '.join(r['filled_from']) if r['repaired'] else 'NOT REPAIRED: no intact microphone'} |")
        if len(rep["repairs"]) > 400:
            L.append(f"| ... | | | | {len(rep['repairs']) - 400} more in report.json |")
    else:
        L.append("No clipping or dropouts found.")
    if rep["clock_trims"]:
        L += ["", "## Clock", ""] + [f"Clock {t['clock']}: leftover drift of {t['ppm']} ppm corrected." for t in rep["clock_trims"]]
    if rep["copies"]:
        L += ["", "## Copies left out", ""] + [f"`{c['file']}` is a copy of {c['copy_of']}." for c in rep["copies"]]
    if rep["left_out"]:
        L += ["", "## Files left out", ""] + [f"`{c['file']}`: {c['why']}." for c in rep["left_out"]]
    if rep["ab"]:
        L += ["", "## A/B clips", ""] + [f"`{c['file']}`: from {c['start']} s, {c['why']}." for c in rep["ab"]]
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------- main

def main():
    global PROCS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("event")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--skip", action="append", default=[])
    p.add_argument("--remap", action="append", default=[], type=lambda s: s.split("=", 1))
    p.add_argument("--span", choices=["ref", "union"], default="ref")
    p.add_argument("--ref")
    p.add_argument("--gate-db", type=float, default=10.0, help="most the noise gate may turn a band down (0: off)")
    p.add_argument("--max-lag-ms", type=float, default=40.0, help="largest delay between microphones to look for")
    p.add_argument("--trim-min", type=float, default=300.0, help="shortest recording (s) whose leftover drift is corrected")
    p.add_argument("--no-trim", action="store_true")
    p.add_argument("--no-level", action="store_true", help="leave audience stretches at the level they were heard")
    p.add_argument("--plain", action="store_true", help="also write mix_plain.wav (before the noise gate)")
    p.add_argument("--room", action="store_true", help="also write room.wav: the steady room noise the gate took out")
    p.add_argument("--ab", type=int, default=3, help="number of A/B clips")
    p.add_argument("--from", dest="start", choices=["stems", "analyse", "mix", "finish"], default="stems")
    p.add_argument("--keep-temp", action="store_true")
    p.add_argument("--threads", type=int, default=4, help="processes to use at once")
    a = p.parse_args()
    PROCS = max(a.threads, 1)
    outdir = os.path.abspath(a.output)
    tmp = os.path.join(outdir, "tmp")
    os.makedirs(tmp, exist_ok=True)
    state = os.path.join(tmp, "state.json")
    order = ["stems", "analyse", "mix", "finish"]
    first = order.index(a.start)

    def load(stage):
        path = state + "." + stage
        if not os.path.isfile(path):
            die(f"nothing to resume from: run without --from (missing {path})")
        with open(path) as f:
            return json.load(f)

    if first == 0:
        st = stage_stems(a, outdir, tmp)
        dump(state + ".stems", st)
    if first <= 1:
        st = stage_analyse(a, st if first == 0 else load("stems"), outdir, tmp)
        dump(state + ".analyse", st)
        dump(state + ".stems", st)      # copies were removed and clocks corrected: redoing this stage starts from here
    if first <= 2:
        log("mixing")
        st = stage_mix(a, st if first <= 1 else load("analyse"), outdir, tmp)
        dump(state + ".mix", st)
    rep = stage_finish(a, st if first <= 2 else load("mix"), outdir, tmp)
    if not a.keep_temp:
        shutil.rmtree(tmp, ignore_errors=True)
    x, y = rep["best_single_microphone"], rep["mix"]
    log(f"done: speech over pauses {x['speech_over_pauses_db']} dB -> {y['speech_over_pauses_db']} dB; "
        f"hum {x['hum_db']} -> {y['hum_db']} dB; clipped samples {x['clipped_samples']} -> {y['clipped_samples']}; "
        f"wrote {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
