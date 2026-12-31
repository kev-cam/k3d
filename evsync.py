#!/usr/bin/env python3
"""evsync - put several recordings of one event on a single clock, using their audio.

  evsync.py scan  REF CAM [CAM ...] -o event.json    measure offset and clock drift
  evsync.py align CAM REF OUTPUT                     write CAM conformed to REF's timeline

"align" takes its arguments in the order a Kdenlive clip job can supply them:
    {source} {param1} {output}      (param1 = path of the reference recording)

Model for each camera:  t_ref = rate * t_cam + offset     (seconds)

Needs ffmpeg/ffprobe, numpy, scipy.
"""
import argparse, json, os, subprocess, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt, fftconvolve

SR = 8000          # analysis sample rate
HOP = 80           # envelope hop: 10 ms
MAX_PPM = 1000     # largest believable clock error


def die(msg):
    sys.exit("evsync: " + msg)


def load_audio(path):
    if not os.path.isfile(path):
        die(f"no such file: {path}")
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0",
                        # keep gaps and a late audio start, so sample index == file time
                        "-af", "aresample=async=1:first_pts=0",
                        "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    if r.returncode or not r.stdout:
        die(f"cannot read audio from {path}: {r.stderr.decode(errors='replace').strip()}")
    x = np.frombuffer(r.stdout, np.float32).astype(np.float64)
    if len(x) < 10 * SR:
        die(f"{path}: need at least 10 s of audio")
    return sosfiltfilt(butter(4, [200, 3400], "bandpass", fs=SR, output="sos"), x)


def envelope(x):
    """Log-energy change per 10 ms: survives different mics, gains and rooms."""
    n = len(x) // HOP
    e = np.log((x[:n * HOP].reshape(n, HOP) ** 2).mean(1) + 1e-8)
    return np.diff(e, prepend=e[0])


def coarse(env_ref, env_cam, chunk_s=30, count=40):
    """Match chunks of cam anywhere in ref. Returns [(t_cam, t_ref, score)]."""
    n = min(int(chunk_s * SR / HOP), len(env_cam), len(env_ref))
    starts = np.unique(np.linspace(0, len(env_cam) - n, count).astype(int))
    csum = np.concatenate([[0], np.cumsum(env_ref ** 2)])
    norm = np.sqrt(csum[n:] - csum[:-n]) + 1e-9
    out = []
    for s in starts:
        c = env_cam[s:s + n]
        cc = fftconvolve(env_ref, c[::-1], "valid") / (norm * (np.linalg.norm(c) + 1e-9))
        k = int(np.argmax(cc))
        out.append((s * HOP / SR, k * HOP / SR, float(cc[k])))
    return out


def consensus(pts):
    """Offset agreed on by the most chunks, allowing for clock drift."""
    best = []
    for tc, tr, _ in pts:
        ok = [p for p in pts
              if abs((p[1] - p[0]) - (tr - tc)) < 0.05 + MAX_PPM * 1e-6 * abs(p[0] - tc)]
        if len(ok) > len(best):
            best = ok
    return best


def gcc_phat(a, b, max_lag):
    """Delay of b relative to a in seconds, plus peak sharpness."""
    n = 2 * len(a)
    X = np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n))
    f = np.fft.rfftfreq(n, 1 / SR)
    X = np.where((f > 200) & (f < 3400), X / (np.abs(X) + 1e-12), 0)
    up = 4
    r = np.fft.irfft(X, n * up)
    m = int(max_lag * SR * up)
    r = np.concatenate([r[-m:], r[:m + 1]])
    k = int(np.argmax(r))
    d = 0.0
    if 0 < k < len(r) - 1:
        den = r[k - 1] - 2 * r[k] + r[k + 1]
        d = 0.5 * (r[k - 1] - r[k + 1]) / den if den else 0.0
    return (k - m + d) / (SR * up), float(r[k] / (r.std() + 1e-12))


def fit_line(t, y):
    """Robust y = p*t + q (iterated trimming)."""
    keep = np.ones(len(t), bool)
    for _ in range(12):
        p, q = np.polyfit(t[keep], y[keep], 1)
        res = y - (p * t + q)
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826
        new = np.abs(res) < max(4 * mad, 0.002)
        if new.sum() < 4 or (new == keep).all():
            break
        keep = new
    return p, q, res, keep


def sync(ref, cam):
    pts = coarse(envelope(ref), envelope(cam))
    good = consensus(pts)
    result = {"matched_chunks": f"{len(good)}/{len(pts)}"}
    if len(good) < 3 or np.median([p[2] for p in good]) < 0.1:
        return {**result, "ok": False, "reason": "no consistent audio match with the reference"}
    tc = np.array([p[0] for p in good]); d = np.array([p[1] - p[0] for p in good])
    slope = np.polyfit(tc, d, 1)[0] if np.ptp(tc) > 600 else 0.0
    slope = float(np.clip(slope, -MAX_PPM * 1e-6, MAX_PPM * 1e-6))
    inter = float(np.median(d - slope * tc))

    # fine pass: 8 s windows, searched near the coarse prediction
    w = 8 * SR
    T, D, Q = [], [], []
    span = np.arange(0, len(cam) - w, max(w, (len(cam) - w) // 300))
    for s in span:
        t = s / SR
        i = int(round((t * (1 + slope) + inter) * SR))
        if i < 0 or i + w > len(ref):
            continue
        lag, q = gcc_phat(cam[s:s + w] * np.hanning(w), ref[i:i + w] * np.hanning(w), 0.3)
        T.append(t + w / SR / 2); D.append((i - s) / SR + lag); Q.append(q)
    T, D, Q = map(np.array, (T, D, Q))
    sel = Q > 7
    if sel.sum() < 4:
        return {**result, "ok": False, "reason": "rough match found, but too little shared sound to refine it"}
    T, D = T[sel], D[sel]
    p, q, res, keep = fit_line(T, D)
    if np.ptp(T[keep]) < 120:       # too short to measure drift
        p, q = 0.0, float(np.median(D[keep])); res = D - q
    bad = float(1 - keep.mean())
    warn = []
    if bad > 0.25:
        warn.append("many windows disagree: the recording may contain a pause, edit or dropped frames")
    if abs(p) * 1e6 > MAX_PPM * 0.9:
        warn.append("clock drift is implausibly large; check this file")
    return {**result, "ok": True, "offset": float(q), "rate": float(1 + p),
            "drift_ppm": round(p * 1e6, 2),
            "residual_ms": round(float(np.sqrt(np.mean(res[keep] ** 2)) * 1e3), 3),
            "windows_used": f"{int(keep.sum())}/{len(keep)}", "warnings": warn}


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration:stream=codec_type,width,height,avg_frame_rate,field_order",
                        "-of", "json", path], capture_output=True, text=True)
    j = json.loads(r.stdout or "{}")
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    return {"duration": float(j.get("format", {}).get("duration", 0)), "video": v}


def report(name, r):
    if not r["ok"]:
        print(f"{name}: NOT SYNCED - {r['reason']} ({r['matched_chunks']} chunks agreed)")
        return
    print(f"{name}: offset {r['offset']:+.4f} s, drift {r['drift_ppm']:+.1f} ppm, "
          f"residual {r['residual_ms']:.2f} ms, windows {r['windows_used']}")
    for w in r["warnings"]:
        print("   warning:", w)


def cmd_scan(a):
    ref = load_audio(a.ref)
    ev = {"version": 1, "model": "t_ref = rate * t_cam + offset",
          "reference": os.path.abspath(a.ref),
          "cameras": [{"file": os.path.abspath(a.ref), **probe(a.ref),
                       "sync": {"ok": True, "offset": 0.0, "rate": 1.0}}]}
    failed = 0
    for c in a.cams:
        s = sync(ref, load_audio(c))
        report(os.path.basename(c), s)
        failed += not s["ok"]
        ev["cameras"].append({"file": os.path.abspath(c), **probe(c), "sync": s})
    with open(a.output, "w") as f:
        json.dump(ev, f, indent=2)
    print("wrote", a.output)
    return 1 if failed else 0


def cmd_align(a):
    if os.path.abspath(a.output) in (os.path.abspath(a.cam), os.path.abspath(a.ref)):
        die("output would overwrite an input")
    s = sync(load_audio(a.ref), load_audio(a.cam))
    report(os.path.basename(a.cam), s)
    if not s["ok"]:
        return 1
    rp, cp = probe(a.ref), probe(a.cam)
    off, rate, dur = s["offset"], s["rate"], rp["duration"]
    fc, maps = [], []
    if cp["video"]:
        fps = (rp["video"] or cp["video"])["avg_frame_rate"]
        # retime, then resample onto the reference frame grid, dropping t<0
        fc.append(f"[0:v:0]setpts=(PTS*{rate:.9f})+({off:.6f}/TB),trim=start=0,"
                  f"fps={fps}:start_time=0,tpad=stop=-1:stop_mode=add,trim=end={dur:.6f}[v]")
        maps += ["-map", "[v]", "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p"]
    # resample to 48000*rate samples per second, then relabel as 48000
    hi = 48000
    cam48 = f"aresample=async=1:first_pts=0,aresample={hi}"
    shift = (f"adelay=delays={round(off * hi)}S:all=1" if off >= 0
             else f"atrim=start_sample={round(-off * hi)},asetpts=PTS-STARTPTS")
    # 8x oversampled relabel gives 1.3 ppm rate resolution
    ov = hi * 8
    fc.append(f"[0:a:0]{cam48},aresample={ov},asetrate={round(ov / rate)},aresample={hi},"
              f"{shift},apad,atrim=end={dur:.6f}[a]")
    maps += ["-map", "[a]", "-c:a", "pcm_s16le" if a.output.lower().endswith((".mkv", ".mov", ".wav")) else "aac"]
    if not a.output.lower().endswith((".mkv", ".mov", ".wav")):
        maps += ["-b:a", "256k"]
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", a.cam,
                        "-filter_complex", ";".join(fc), *maps, "-t", f"{dur:.6f}", a.output])
    if r.returncode:
        die("ffmpeg failed")
    print("wrote", a.output)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("ref"); s.add_argument("cams", nargs="+")
    s.add_argument("-o", "--output", default="event.json"); s.set_defaults(fn=cmd_scan)
    s = sub.add_parser("align"); s.add_argument("cam"); s.add_argument("ref"); s.add_argument("output")
    s.set_defaults(fn=cmd_align)
    a = p.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
