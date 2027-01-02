#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evsync - put several recordings of one event on a single clock, using their audio.

  evsync.py event FILE_OR_FOLDER... -o event.json    whole event, no reference named
  evsync.py picture event.json                       then: how far each camera's pictures are off
  evsync.py scan  REF CAM [CAM ...] -o event.json    measure offset and clock drift against REF
  evsync.py align CAM REF OUTPUT                     write CAM conformed to REF's timeline

"align" takes its arguments in the order a Kdenlive clip job can supply them:
    {source} {param1} {output}      (param1 = path of the reference recording)

Model for each file:  t_ref = rate * t_cam + offset     (seconds)
Both times are the files' own timestamps. Those need not start at zero, and a long recording
that the camera split into several files keeps counting from one file to the next, so all the
files of such a recording share one rate and offset ("recordings", and "in_recording" for each
file).

"clip_offset" is the same result the way an editor shows it, with each clip counted from its
first video frame (or first sound, if it has no video):
    t_ref_clip = rate * t_cam_clip + clip_offset
"First video frame" is the stream's start time, its first key frame. A camcorder file can hold two
pictures before that one, and a program that counts decoded pictures from 0 is then two frames
out: work with the pictures' own timestamps.

"event" takes every recording of an event (files, or folders searched for sound and video
files) and needs no reference:
  1. each file's sound is decoded once and kept in a cache folder (--cache); a rerun reads
     the cache, not the source (--cache-only stops after this step; --no-decode uses only
     what is already in the cache). The matches found between recordings are kept there too. The channels are added into one. Where one channel
     carries another's signal upside down (a balanced feed on a stereo input), the plain
     sum cancels that feed and keeps what the channels share; it is used unless it is
     12 dB quieter than the sum with the channel turned over ("sound_mix" says which);
  2. files one recording was split into are joined;
  3. derived files are left out, each with its reason ("left_out"): a finished edit or copy
     written by an encoding program, a normalised copy, one channel saved as its own file,
     a duplicate, a mix or cut of another recording's sound (a file that fits another to
     a few hundredths of a millisecond with no drift was made from it: two devices never
     agree that well). Such a file still gets its place on the event clock, from that fit
     ("in_recording" in its "left_out" entry), for whoever works from a project that uses it;
  4. files that share one clock exactly are tied together ("same_clock"): the files of one
     multi-track recorder, a clip and its sidecar sound file;
  5. the reference is the recording that shares sound with the most others, a sound recorder
     that spans the event for preference ("reference_choice"). --ref FILE names the clock to
     count on instead; the fits still go through the recording chosen here;
  6. every other recording is fitted to the reference; one that shares no sound with it is
     placed through a recording that does, and marked "indirect" with "via";
  7. pairs of placed recordings are also fitted to each other directly, and the worst
     disagreement round such a loop is reported ("loops");
  8. a wrong place is worse than none, so places that cannot be right are looked for. Music
     played twice, or chance, can match a recording to the wrong moment. A match is set aside
     ("matches_set_aside", each with its reason) and everything is placed again when
       - both recordings come from one camera (it cannot have recorded one moment twice);
       - a loop does not close to 60 ms: the match in it that rests on the least sound goes;
       - it is a weak match, and the camera's own clock puts the recording elsewhere, going by
         that camera's other recordings; or nothing else confirms it at all;
       - it is a weak match that alone ties two parts of the event together (a morning and an
         afternoon), and the clock of a camera that filmed both says they lie elsewhere.
     The camera's clock is read from inside the files. It may be hours wrong; what counts is
     that it holds to a second from one file of a camera to the next. Where two cameras both
     contradict a sound recorder by the same time, the recorder was stopped for that long and
     went on in the same file: the places stay, with a warning.
Each placed recording says how far it can be trusted: "confidence" is "confirmed" (another
recording, or its camera's clock, says the same) or "one match only"; "confirmed_by" names
the others; "good_to_ms" is how well they agree; "camera_clock" is what the clock says.
Recordings that share no sound with the reference's group, even indirectly, are put on a
clock of their own ("groups") and are not given a place on the event clock. Where a camera's
clock is known from its other files, the file has "by_camera_clock" (about where it belongs,
to a second) and the group "by_clock".

A clip that shares less than two minutes of sound with the recording it is fitted to, or whose
delays scatter too much for its length, cannot show its own clock drift ("drift_measured" is false). It is placed where its sound fits and
runs at the rate of the recording it was fitted to ("rate_from"), so the drift printed for
it is that recording's, not its own. The error this can leave at the ends of such a clip is
under 3 ms for a clock 50 ppm out. A clock that does not run steadily (some screen recorders) gets
a warning that says by how much it wanders: one rate per recording cannot follow it.

A file with too little sound to place (under 4 s), or none, is reported as not placed; it
does not stop the run, in "scan" or in "event".

Known limit ("limits"): a recording is placed by when the sound reached its own microphone.
Sound takes 2.9 ms per metre, 29 ms for 10 m (about one video frame), so two microphones at
different distances from the speaker are placed that far apart. The loop check cannot see
this. For the pictures it can be measured:

"picture" looks for moments at which the picture of two cameras changes at once (a slide change,
a light), times each in both to a fraction of a picture, and compares them on the clock set by
sound. The result is added to the event file, beside the sound result, which is not changed:
"picture" on every recording and on each of its files, with
    offset      seconds, or null where "measured" is false ("reason" says why)
    spread_ms   scatter of the single steps; error_ms: how well their middle is known
    steps       how many were used, and against which recordings ("against")
Which way it goes, and what to do with it. Light arrives at once, sound does not. A clock set by
sound therefore puts a camera's pictures too early, by the time sound took from the speaker to
that camera's own microphone. A camera can also record its picture and its sound out of step by
itself, by tens of milliseconds, either way. The measured difference between two cameras holds both
and cannot tell them apart; where the cameras' places are known, the way of the sound can be worked
out, and what is left is the cameras' own doing. (Seen for real: two cameras equally far from the
speaker, 12 to 15 ms apart.) To show its pictures in step with the sound of the event clock (the
reference, or a mix lined up with it), show them later by the offset:
    event time to show a picture at = rate * t_cam + offset + picture.offset
    the picture for event time t    : t_cam = (t - offset - picture.offset) / rate
To cut from one camera to another, use each one's own offset. Only the difference between the two
matters there, and that is what was measured. The camera's own sound is not moved.
Whose ears count: the listener hears the event clock's sound, and a speaker's lips move when the
sound leaves, so the whole way to the camera's microphone is to be made up, however near the
reference microphone was. Slide changes cannot show the way to the nearest camera: its offset is
taken as 0 ("zero"), and all offsets are then too small by that one amount. Recordings that could not
be compared with each other, even through a third, have a zero each (top-level "picture": "zeros").
--distance FILE METRES gives the sound's way for any one camera and completes all that share its zero
(if a loudspeaker was nearer than the speaker, measure to that). What that camera's own picture and
sound are out of step by stays unknown: only a clap or lips in its own recording show it. error_ms
counts the scatter of the steps only. Against a known truth (the test) the offset was up to 7 ms
out, so count on two to three times error_ms. The measured steps are kept in the file: a later
"event" run that writes to the same file works the offsets out again for the new placement, and so
does --again.

Needs ffmpeg/ffprobe, numpy, scipy.
"""
import argparse, hashlib, json, os, re, subprocess, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # the work is spread over processes (-j); threads inside them only get in the way
import numpy as np
import scipy.fft as sfft
from scipy.signal import butter, sosfiltfilt, CZT

SR = 8000          # analysis sample rate
HOP = 80           # envelope hop: 10 ms
MAX_PPM = 1000     # largest believable clock error
SOUND_MS_PER_M = 1000 / 343.0
CACHE_V = 3
PAIRS_V = 1        # raise when the matching itself changes: matches kept in the cache are then made again
EXC_N, EXC_LEN = 12, 2 * SR        # per-channel excerpts kept in the cache: 12 of 2 s
VIDEO_EXT = {".mts", ".m2ts", ".m2t", ".ts", ".mp4", ".m4v", ".mov", ".mkv", ".avi", ".mxf", ".webm", ".mpg", ".wmv", ".3gp"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".wma", ".aif", ".aiff"}
PROJECT_EXT = {".kdenlive", ".mlt", ".prproj", ".drp", ".fcpxml", ".osp", ".veg", ".aup", ".aup3"}
BAND = butter(4, [200, 3400], "bandpass", fs=SR, output="sos")


def die(msg):
    sys.exit("evsync: " + msg)


def read_audio(path, least=4):
    """First audio stream as mono at SR. Sample 0 is the stream's first timestamp (probe()'s
    audio_start), whatever else is in the file; gaps inside the stream are kept as silence.
    Raises ValueError, with the reason, when the file has no sound that can be used."""
    if not os.path.isfile(path):
        raise ValueError("no such file")
    if int((probe(path)["audio"] or {}).get("channels") or 0) == 2:
        try:                                        # stereo: one channel may carry the other upside down
            x = mixdown(decode(path, 2))[0] / 32768.0
        except IOError as e:
            raise ValueError(f"its sound cannot be read: {e}")
    else:
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0",
                            "-af", "aresample=async=1",
                            "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
        if r.returncode or not r.stdout:
            raise ValueError("its sound cannot be read: " + (r.stderr.decode(errors="replace").strip()[-300:] or "nothing came out"))
        x = np.frombuffer(r.stdout, np.float32).astype(np.float64)
    if len(x) < least * SR:
        raise ValueError(f"too short to place by its sound: {len(x) / SR:.1f} s, and at least {least} s are needed")
    return sosfiltfilt(BAND, x)


def load_audio(path):
    """The same for a file the run cannot do without (the reference): stop when it is unusable."""
    try:
        return read_audio(path, 10)
    except ValueError as e:
        die(f"{path}: {e}")


def envelope(x):
    """Log-energy change per 10 ms: survives different mics, gains and rooms."""
    n = len(x) // HOP
    e = np.log((x[:n * HOP].reshape(n, HOP).astype(np.float64) ** 2).mean(1) + 1e-8)
    return np.diff(e, prepend=e[0])


def slide_over(long, n, chunks):
    """Likeness of each chunk (n samples) with every place in long: yields, per chunk, the normalised
    cross-correlation (1.0 for the same). Long is cut into overlapping blocks that are transformed
    once for all chunks, which is some 20 times quicker than a transform of everything per chunk."""
    M = len(long) - n + 1
    B = sfft.next_fast_len(max(4 * n, 16384), real=True)
    step = B - n + 1
    nb = -(-M // step)
    x = np.zeros((nb - 1) * step + B, np.float32)
    x[:len(long)] = long
    X = sfft.rfft(np.lib.stride_tricks.sliding_window_view(x, B)[::step], axis=1)
    csum = np.concatenate([[0], np.cumsum(np.asarray(long, np.float64) ** 2)])
    norm = (np.sqrt(np.maximum(csum[n:] - csum[:-n], 0)) + 1e-9).astype(np.float32)
    for c in chunks:
        r = sfft.irfft(X * np.conj(sfft.rfft(np.asarray(c, np.float32), B)), B, axis=1)[:, :step].ravel()[:M]
        yield r / (norm * np.float32(np.linalg.norm(c) + 1e-9))


def coarse(env_ref, env_cam, chunk_s=30, count=40):
    """Match chunks of cam anywhere in ref. Returns [(t_cam, t_ref, score)]."""
    n = min(int(chunk_s * SR / HOP), len(env_cam), len(env_ref))
    starts = np.unique(np.linspace(0, len(env_cam) - n, count).astype(int))
    out = []
    for s, cc in zip(starts, slide_over(env_ref, n, (env_cam[s:s + n] for s in starts))):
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


_ZOOM = {}


def gcc_phat(a, b, max_lag):
    """Delay of b relative to a in seconds, plus peak sharpness."""
    n, up = 2 * len(a), 4
    m = int(max_lag * SR * up)
    if (n, m) not in _ZOOM:
        if len(_ZOOM) >= 16:                        # short clips each have a window length of their own
            _ZOOM.clear()
        # the inverse transform, at 4 times the sample rate, of the 200 to 3400 Hz bins alone and for the
        # wanted lags alone: the same numbers as a full one, in a fraction of the time
        f = np.fft.rfftfreq(n, 1 / SR)
        k = np.flatnonzero((f > 200) & (f < 3400))
        N = n * up
        _ZOOM[n, m] = (slice(k[0], k[-1] + 1), CZT(len(k), 2 * m + 1, w=np.exp(2j * np.pi / N), a=np.exp(2j * np.pi * m / N)),
                       2 / N * np.exp(2j * np.pi * k[0] * np.arange(-m, m + 1) / N))
    band, zoom, turn = _ZOOM[n, m]
    X = sfft.rfft(b, n)[band] * np.conj(sfft.rfft(a, n)[band])
    r = (zoom(X / (np.abs(X) + 1e-12)) * turn).real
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


def fitted(T, D):
    """Clock model from (timestamp in cam, delay to ref) points."""
    p, q, res, keep = fit_line(T, D)
    # how well the slope is known, if the windows' errors are independent: 10 ppm is 1 ms in 100 s
    unsure = np.sqrt(np.mean(res[keep] ** 2) / keep.sum()) / (np.std(T[keep]) + 1e-9)
    measured = bool(np.ptp(T[keep]) >= 120 and unsure < 10e-6)
    if not measured:                # too short or too scattered to measure drift
        p, q = 0.0, float(np.median(D[keep]))
        res = D - q
    warn = []
    if 1 - keep.mean() > 0.25:
        warn.append("many windows disagree: the recording may contain a pause, edit or dropped frames")
    if abs(p) * 1e6 > MAX_PPM * 0.9:
        warn.append("clock drift is implausibly large; check this file")
    return {"ok": True, "offset": float(q), "rate": float(1 + p),
            "drift_ppm": round(float(p) * 1e6, 2), "drift_measured": measured,
            "residual_ms": round(float(np.sqrt(np.mean(res[keep] ** 2)) * 1e3), 3),
            "windows_used": f"{int(keep.sum())}/{len(keep)}", "warnings": warn}


def refine(ref, cam, slope, inter, w, starts):
    """Fine pass: windows of cam (w samples, at starts) against ref near the rough prediction
    index_ref = index_cam * (1 + slope) + inter. Returns window centres (s from cam's first
    sample), delays to ref, and the sharpness of each match."""
    T, D, Q = [], [], []
    win = np.hanning(w)
    for s in starts:
        t = s / SR
        i = int(round((t * (1 + slope) + inter) * SR))
        if i < 0 or i + w > len(ref):
            continue
        lag, q = gcc_phat(cam[s:s + w] * win, ref[i:i + w] * win, 0.3)
        T.append(t + w / SR / 2); D.append((i - s) / SR + lag); Q.append(q)
    return np.array(T), np.array(D), np.array(Q)


def sync(ref, cam, r0=0.0, c0=0.0):
    """Match cam to ref; r0 and c0 are the timestamps of their first samples.
    Returns (result, points): points = (timestamp in cam, delay to ref) per usable window, or None."""
    if len(cam) < 120 * SR and len(cam) <= len(ref):
        # a short clip has too few 30 s chunks to agree among themselves: the fine pass decides
        # between the few best places of the whole clip and of its halves
        r = rough({"x": ref, "env": envelope(ref), "t0": r0, "dur": len(ref) / SR},
                  {"x": cam, "env": envelope(cam), "t0": c0, "dur": len(cam) / SR})
        if not r["ok"]:
            return {"matched_chunks": "0/1", "ok": False, "reason": "no consistent audio match with the reference"}, None
        return {"matched_chunks": "1/1", **fitted(*r["pts"])}, r["pts"]
    pts = coarse(envelope(ref), envelope(cam))
    good = consensus(pts)
    result = {"matched_chunks": f"{len(good)}/{len(pts)}"}
    if len(good) < 3 or np.median([p[2] for p in good]) < 0.1:
        return {**result, "ok": False, "reason": "no consistent audio match with the reference"}, None
    tc = np.array([p[0] for p in good]); d = np.array([p[1] - p[0] for p in good])
    slope = np.polyfit(tc, d, 1)[0] if np.ptp(tc) > 600 else 0.0
    slope = float(np.clip(slope, -MAX_PPM * 1e-6, MAX_PPM * 1e-6))
    inter = float(np.median(d - slope * tc))

    # fine pass: 8 s windows, searched near the coarse prediction
    w = 8 * SR
    T, D, Q = refine(ref, cam, slope, inter, w, np.arange(0, len(cam) - w, max(w, (len(cam) - w) // 300)))
    sel = Q > 7
    if sel.sum() < 4:
        return {**result, "ok": False, "reason": "rough match found, but too little shared sound to refine it"}, None
    T, D = T[sel] + c0, D[sel] + r0 - c0          # from sample counts to the files' own timestamps
    return {**result, **fitted(T, D)}, (T, D)


def probe(path):
    """Length and the file's own starting timestamps (None where the file does not say)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration,start_time:format_tags:stream=codec_type,codec_name,width,height,"
                        "avg_frame_rate,field_order,start_time,sample_rate,channels,duration,duration_ts",
                        "-of", "json", path], capture_output=True, text=True)
    j = json.loads(r.stdout or "{}")
    num = lambda d, k: float(d[k]) if d and d.get(k) not in (None, "N/A") else None
    first = lambda k: next((s for s in j.get("streams", []) if s.get("codec_type") == k), None)
    tags = {k.lower(): v for k, v in ((j.get("format") or {}).get("tags") or {}).items()}
    return {"duration": num(j.get("format"), "duration") or 0.0, "start": num(j.get("format"), "start_time"),
            "video": first("video"), "video_start": num(first("video"), "start_time"),
            "audio_start": num(first("audio"), "start_time"),
            "audio": first("audio"), "encoder": tags.get("encoder")}


def zero(p):
    """Where an editor starts counting a clip: its first video frame, or else its first sound."""
    v = p.get("video_start") if p.get("video") else None
    return v if v is not None else (p.get("audio_start") or 0.0)


def clip_offset(s, cam, ref):
    return s["rate"] * zero(cam) + s["offset"] - zero(ref)


def follows(a, b):
    """Is b the next file of the recording a belongs to? Its timestamps carry straight on from a's,
    and where both were matched on their own, their clocks agree at the join."""
    if a["start"] is None or b["start"] is None or b["start"] <= a["start"]:
        return False
    if abs(b["start"] - a["start"] - a["duration"]) > 0.1:
        return False
    sa, sb = a["sync"], b["sync"]
    return not (sa["ok"] and sb["ok"]) or abs((sa["rate"] - sb["rate"]) * b["start"] + sa["offset"] - sb["offset"]) < 0.1


def recordings(cams, points, ref):
    """A camera splits a long recording into files whose timestamps run on from one to the next.
    Group those, and fit each group as one clock. Sets cam["in_recording"] for every file of a
    recording that could be fitted, also for a file that could not be matched alone."""
    out, folder = [], {}
    for c in cams:
        folder.setdefault(os.path.dirname(c["file"]), []).append(c)
    for lst in folder.values():
        lst.sort(key=lambda c: (c["start"] is None, c["start"] or 0, c["file"]))
        groups = []
        for c in lst:
            g = next((g for g in groups if follows(g[-1], c)), None)
            if g:
                g.append(c)
            else:
                groups.append([c])
        for g in groups:
            rec = {"files": [c["file"] for c in g], "ok": False}
            have = [points[c["file"]] for c in g if points.get(c["file"])]
            if len(g) == 1:
                rec.update({k: v for k, v in g[0]["sync"].items() if k != "matched_chunks"})
            elif have:
                rec.update(fitted(np.concatenate([p[0] for p in have]), np.concatenate([p[1] for p in have])))
            else:
                rec["reason"] = "none of its files could be matched"
            if rec["ok"]:
                rec["clip_offset"] = clip_offset(rec, g[0], ref)
                for c in g:
                    c["in_recording"] = {"index": len(out), "rate": rec["rate"], "offset": rec["offset"],
                                         "clip_offset": clip_offset(rec, c, ref)}
            out.append(rec)
    return out


def report(name, r):
    if not r["ok"]:
        print(f"{name}: NOT SYNCED - {r['reason']}" + (f" ({r['matched_chunks']} chunks agreed)" if "matched_chunks" in r else ""))
        return
    print(f"{name}: clip offset {r['clip_offset']:+.4f} s, drift {r['drift_ppm']:+.1f} ppm, "
          f"residual {r['residual_ms']:.2f} ms, windows {r['windows_used']}")
    for w in r["warnings"]:
        print("   warning:", w)


def measure(ref, rp, path):
    """One file against the reference. A file with no usable sound is reported, not fatal."""
    cp = probe(path) if os.path.isfile(path) else {"duration": 0.0, "start": None, "video": None, "video_start": None,
                                                    "audio_start": None, "audio": None, "encoder": None}
    try:
        s, pts = sync(ref, read_audio(path), rp["audio_start"] or 0.0, cp["audio_start"] or 0.0)
    except ValueError as e:
        s, pts = {"ok": False, "reason": str(e)}, None
    if s["ok"]:
        s["clip_offset"] = clip_offset(s, cp, rp)
    report(os.path.basename(path), s)
    return cp, s, pts


def cmd_scan(a):
    ref, rp = load_audio(a.ref), probe(a.ref)
    ev = {"version": 2,
          "model": "t_ref = rate * t_cam + offset, in each file's own timestamps; "
                   "t_ref_clip = rate * t_cam_clip + clip_offset, each clip counted from its first video frame",
          "reference": os.path.abspath(a.ref),
          "cameras": [{"file": os.path.abspath(a.ref), **rp,
                       "sync": {"ok": True, "offset": 0.0, "rate": 1.0, "clip_offset": 0.0}}]}
    cams, points = [], {}
    for c in a.cams:
        cp, s, pts = measure(ref, rp, c)
        cams.append({"file": os.path.abspath(c), **cp, "sync": s})
        points[cams[-1]["file"]] = pts
    ev["recordings"] = recordings(cams, points, rp)
    for r in ev["recordings"]:
        if len(r["files"]) > 1:
            report(f"one recording, {len(r['files'])} files, {os.path.basename(r['files'][0])} to "
                   f"{os.path.basename(r['files'][-1])}", r)
    ev["cameras"] += cams
    with open(a.output, "w") as f:
        json.dump(ev, f, indent=2)
    print("wrote", a.output)
    return 0 if all("in_recording" in c for c in cams) else 1


def cmd_align(a):
    if os.path.abspath(a.output) in (os.path.abspath(a.cam), os.path.abspath(a.ref)):
        die("output would overwrite an input")
    rp = probe(a.ref)
    cp, s, _ = measure(load_audio(a.ref), rp, a.cam)
    if not s["ok"]:
        return 1
    # the output's clock starts where an editor starts the reference clip
    rate, off, dur = s["rate"], s["offset"] - zero(rp), rp["duration"]
    fc, maps = [], []
    if cp["video"]:
        fps = (rp["video"] or cp["video"])["avg_frame_rate"]
        # -copyts: PTS here is the file's own timestamp. Retime, then resample onto the reference frame grid, dropping t<0
        fc.append(f"[0:v:0]setpts=(PTS*{rate:.9f})+({off:.6f}/TB),trim=start=0,"
                  f"fps={fps}:start_time=0,tpad=stop=-1:stop_mode=add,trim=end={dur:.6f}[v]")
        maps += ["-map", "[v]", "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p"]
    # audio: count samples from the stream's first timestamp, resample to 48000*rate samples per
    # second, relabel as 48000, then move to where that first sample belongs
    hi = 48000
    aoff = rate * (cp["audio_start"] or 0.0) + off
    shift = (f"adelay=delays={round(aoff * hi)}S:all=1" if aoff >= 0
             else f"atrim=start_sample={round(-aoff * hi)},asetpts=PTS-STARTPTS")
    # 8x oversampled relabel gives 1.3 ppm rate resolution
    ov = hi * 8
    fc.append(f"[0:a:0]aresample=async=1,asetpts=N/SR/TB,aresample={ov},asetrate={round(ov / rate)},aresample={hi},"
              f"{shift},apad,atrim=end={dur:.6f}[a]")
    maps += ["-map", "[a]", "-c:a", "pcm_s16le" if a.output.lower().endswith((".mkv", ".mov", ".wav")) else "aac"]
    if not a.output.lower().endswith((".mkv", ".mov", ".wav")):
        maps += ["-b:a", "256k"]
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-copyts", "-i", a.cam,
                        "-filter_complex", ";".join(fc), *maps, "-t", f"{dur:.6f}", a.output])
    if r.returncode:
        die("ffmpeg failed")
    print("wrote", a.output)
    return 0


# ---------------------------------------------------------------------------------------------
# event: every recording of an event on one clock, no reference named
# ---------------------------------------------------------------------------------------------

def base(f):
    return os.path.basename(f)


def stem(f):
    return os.path.splitext(os.path.basename(f))[0]


def gather(inputs):
    """The files named, plus every sound or video file below the folders named (hidden folders skipped)."""
    found = []
    for p in inputs:
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() != "k3d")      # k3d: this project's own results
                found += [os.path.join(root, n) for n in sorted(names)      # "._x": a Mac's notes about x, not a recording
                          if os.path.splitext(n)[1].lower() in VIDEO_EXT | AUDIO_EXT and not n.startswith("._")]
        elif os.path.isfile(p):
            found.append(p)
        else:
            die(f"no such file or folder: {p}")
    out = []
    for f in map(os.path.abspath, found):
        if f not in out:
            out.append(f)
    return out


def decode(path, channels, stated=None):
    """First audio stream at SR as int16, one column per channel. Sample 0 is the stream's first
    timestamp; gaps inside the stream are kept as silence. stated: the length in seconds the file
    gives for its sound, to check the decode against."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-vn", "-sn", "-dn",
           "-af", "aresample=async=1", "-ar", str(SR)]
    if not channels:
        cmd += ["-ac", "1"]; channels = 1
    r = subprocess.run(cmd + ["-f", "s16le", "-"], capture_output=True)
    err = r.stderr.decode(errors="replace").strip()[-300:]
    if not r.stdout and r.returncode == 0 and not err:
        return np.zeros((0, max(channels, 1)), np.int16)       # a sound track with nothing in it
    if not r.stdout:
        raise IOError(err or "no sound came out")
    x = np.frombuffer(r.stdout, np.int16)
    x = x[:len(x) // channels * channels].reshape(-1, channels)
    if stated is None:
        return x
    # A decode can stop early without saying so (ffmpeg killed, a read error on a busy disk): what
    # came out must not pass for the whole file. Whole = ffmpeg ended well and the sound is as long
    # as the file says. If not, read again; a file that comes out the same twice really is short.
    whole = lambda y, rc: rc == 0 and len(y) / SR >= stated - max(1.0, 0.01 * stated)
    if whole(x, r.returncode):
        return x
    for _ in range(2):
        r2 = subprocess.run(cmd + ["-f", "s16le", "-"], capture_output=True)
        y = np.frombuffer(r2.stdout, np.int16)
        y = y[:len(y) // channels * channels].reshape(-1, channels)
        if whole(y, r2.returncode) or (r2.returncode == 0 and r.returncode == 0 and len(y) == len(x) and len(y)):
            return y
        x, r = (y, r2) if len(y) >= len(x) else (x, r)
    raise IOError(f"the decoder stopped after {len(x) / SR:.0f} s of {stated:.0f} s, three times"
                  + (f": {err}" if err else ""))


def mixdown(x):
    """All channels as one: (mono int16, the other mix or None, what was done or None).
    A balanced feed wired to a stereo input puts one signal on two channels, upside down on one of
    them. The plain sum then cancels that feed and keeps whatever both channels carry the same way
    up (a camera's own microphones, say). Turning the upside-down channel over first does the
    opposite. The plain sum is used unless it is more than 12 dB quieter than the other mix, which
    means there is nothing but the feed; the mix not used is returned too, to be kept."""
    if x.shape[1] == 1:
        return x[:, 0].copy(), None, None
    step = 1 << 22
    dot = lambda a, b: sum(float(np.dot(a[i:i + step].astype(np.float64), b[i:i + step])) for i in range(0, len(a), step))
    mix, turned = x[:, 0].astype(np.float32), []
    for j in range(1, x.shape[1]):
        c = x[:, j].astype(np.float32)
        den = np.sqrt(dot(mix, mix) * dot(c, c))
        if den > 0 and dot(mix, c) / den < -0.3:
            c = -c
            turned.append(j + 1)
        mix += c
    plain = x.mean(1).round().astype(np.int16)
    if not turned:
        return plain, None, None
    over = (mix / x.shape[1]).round().astype(np.int16)
    db = 10 * np.log10((dot(over, over) + 1.0) / (dot(plain, plain) + 1.0))       # how much quieter the plain sum is
    info = {"upside_down": turned, "used": "turned over" if db > 12 else "plain sum", "plain_sum_quieter_db": round(float(db), 1)}
    return (over, plain, info) if db > 12 else (plain, over, info)


def mix_note(m):
    """The same in words, for the report."""
    ch = ", ".join(map(str, m["upside_down"]))
    if m["used"] == "turned over":
        return (f"channel {ch} carries channel 1 upside down: it was turned over before the channels were added "
                f"(the plain sum is {m['plain_sum_quieter_db']:.0f} dB quieter)")
    return (f"channel {ch} carries a signal upside down that channel 1 carries the right way up: the plain sum was used, "
            f"which cancels that signal and keeps what the channels share ({m['plain_sum_quieter_db']:.0f} dB quieter); "
            "the other mix is kept in the cache")


def excerpts(x):
    """Short stretches of every channel at fixed fractions of the length: (channels, EXC_N, samples).
    Two files of the same length can be compared channel by channel from these alone."""
    n = len(x); L = min(EXC_LEN, n)
    at = [min(max(int((k + 0.5) / EXC_N * n) - L // 2, 0), n - L) for k in range(EXC_N)]
    return np.stack([x[a:a + L].T for a in at], axis=1) if L else np.zeros((x.shape[1], EXC_N, 0), np.int16)


def cache_file(cache, path, st):
    key = hashlib.sha1(f"{base(path)}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]
    return os.path.join(cache, f"{base(path)}.{key}.npz")


def analyse(path, cache, read=True, load=True):
    """Probe and sound of one file: from the cache when it is there, else read once and kept.
    The cache entry is named by the file's name, size and date, not by where the file is.
    read=False: never read the source; load=False: only make sure the entry exists."""
    st = os.stat(path)
    me = {"file": path, "size": st.st_size, "mtime": st.st_mtime}
    cf = cache_file(cache, path, st)
    nothing = {"duration": 0.0, "start": None, "video": None, "video_start": None, "audio_start": None, "audio": None,
               "encoder": None, **me, "mono": np.zeros(0, np.int16), "chan": np.zeros((1, EXC_N, 0), np.int16), "n": 0}
    if os.path.isfile(cf) or (not read and (time.sleep(1) or os.path.isfile(cf))):
        for turn in range(6):
            try:
                with np.load(cf) as z:
                    meta = json.loads(str(z["meta"]))
                    if meta.get("v") == CACHE_V and not load:
                        return {**nothing, "note": None, "cached": True}
                    if meta.get("v") == CACHE_V:
                        return {**meta["probe"], **me, "mono": z["mono"], "chan": z["chan"], "n": len(z["mono"]),
                                "note": meta["note"], "mix": meta.get("mix"), "cached": True}
                break
            except Exception as e:
                if read and not isinstance(e, (MemoryError, OSError)):
                    break                           # a broken entry: decode again
                if turn == 5:                       # never go on without the file as if it had no sound
                    die(f"{cf}: this cache entry could not be read ({e!r})")
                time.sleep(3 * (turn + 1))          # the machine may be short of something for a moment
    try:
        with open(path, "rb") as f:
            f.read(1)
    except OSError as e:
        return {**nothing, "note": f"cannot be opened ({e.strerror or e})", "cached": False}
    p, note, x = probe(path), None, np.zeros((0, 1), np.int16)
    if not read:
        return {**nothing, "note": "not in the cache, and --no-decode was given" if p["audio"] or p["video"]
                else "not a sound or video file that can be read", "cached": False}
    if not p["audio"]:
        note = "no sound track" if p["video"] else "not a sound or video file that can be read"
    else:
        try:
            d = p["audio"].get("duration")
            x = decode(path, int(p["audio"].get("channels") or 0), float(d) if d not in (None, "N/A") else p["duration"] or None)
        except IOError as e:
            note = f"sound could not be read ({e})"
        if note is None and len(x) == 0:
            note = "its sound track is empty"
    mono, other, mix = mixdown(x)
    chan = excerpts(x)
    if p["audio"] or p["video"]:
        if not (note or "").startswith("sound could not"):
            tmp = f"{cf}.{os.getpid()}.part"
            with open(tmp, "wb") as f:
                np.savez(f, mono=mono, chan=chan, **({} if other is None else {"other": other}),
                         meta=np.array(json.dumps({"v": CACHE_V, "sr": SR, "probe": p, "note": note, "mix": mix})))
            os.replace(tmp, cf)
    return {**p, **me, "mono": mono, "chan": chan, "n": len(mono), "note": note, "mix": mix, "cached": False}


def pmap(fn, jobs, workers):
    """Run jobs side by side in forked processes (they read the recordings from _N)."""
    if workers < 2 or len(jobs) < 2 or not hasattr(os, "fork"):
        return [fn(j) for j in jobs]
    import multiprocessing
    with multiprocessing.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        return pool.map(fn, jobs, chunksize=1)


def runs_on(a, b):
    """Is b the next file of the recording a belongs to, going by the timestamps and the format?"""
    if a["start"] is None or b["start"] is None or b["start"] <= a["start"]:
        return False
    if abs(b["start"] - a["start"] - a["duration"]) > 0.1:
        return False
    sig = lambda f: [(s or {}).get(k) for s in (f["video"], f["audio"])
                     for k in ("codec_name", "width", "height", "avg_frame_rate", "sample_rate", "channels")]
    return sig(a) == sig(b)


def note_rates(place, ref):
    """A recording that shares under two minutes of sound with the one it was fitted to cannot show
    its own drift: the fit gives it that recording's rate. Say whose rate it runs at ("rate_from")."""
    for u, p in place.items():
        if u != ref and not p.get("drift_measured", True):
            p["rate_from"] = p["via"] if p["via"] is not None else ref


def chains(infos):
    """Files grouped into recordings: a camera's chain of files, or a single file."""
    folder, out = {}, []
    for f in infos:
        folder.setdefault(os.path.dirname(f["file"]), []).append(f)
    for lst in folder.values():
        lst.sort(key=lambda c: (c["start"] is None, c["start"] or 0, c["file"]))
        groups = []
        for c in lst:
            g = next((g for g in groups if runs_on(g[-1], c)), None)
            if g:
                g.append(c)
            else:
                groups.append([c])
        out += groups
    return out


def make_node(fs):
    """One recording: its files' sound laid end to end on the files' own timestamps."""
    for f in fs:
        f["t0"] = f["audio_start"] if f["audio_start"] is not None else (f["start"] or 0.0)
    have = [f for f in fs if len(f["mono"])]
    t0 = have[0]["t0"] if have else fs[0]["t0"]
    if len(have) == 1:
        x = have[0]["mono"].astype(np.float64)
    else:
        x = np.zeros(max([int(round((f["t0"] - t0) * SR)) + len(f["mono"]) for f in have], default=0))
        for f in have:
            i = int(round((f["t0"] - t0) * SR))
            x[i:i + len(f["mono"])] = f["mono"]
    quiet = len(x) == 0 or float(np.sqrt(np.mean(x ** 2))) < 3.0       # under -80 dB
    sec = len(x) // SR                                                 # seconds with any sound in them at all
    active = int((np.sqrt((x[:sec * SR].reshape(sec, SR) ** 2).mean(1)) > 3.0).sum()) if sec else 0
    x = sosfiltfilt(BAND, x / 32768).astype(np.float32) if len(x) >= SR else x.astype(np.float32)
    return {"files": fs, "t0": t0, "x": x, "env": envelope(x) if len(x) >= SR else np.zeros(0), "dur": len(x) / SR,
            "quiet": quiet, "active": active, "sparse": sec >= 60 and active < 0.1 * sec,
            "audio_only": not any(f["video"] for f in fs), "name": base(fs[0]["file"]),
            "key": hashlib.sha1("|".join(f"{base(f['file'])} {f.get('size')} {int(f.get('mtime') or 0)}" for f in fs).encode()).hexdigest()[:16]}


def sound_length(f):
    """Length of a file's sound in seconds: what was decoded (the length a file states can be off)."""
    return f["n"] / SR if f.get("n") else f["duration"]


def channel_likeness(ca, cb):
    """Two files of the same length, compared channel by channel from their excerpts.
    Returns (likeness, level): likeness[i][j] is 1.0 when channel i of a is channel j of b;
    level[i][j] is how much louder a's is, in dB."""
    fa, fb = (sosfiltfilt(BAND, c.astype(np.float64), axis=-1) for c in (ca, cb))
    like, level = np.zeros((len(fa), len(fb))), np.zeros((len(fa), len(fb)))
    for i in range(len(fa)):
        for j in range(len(fb)):
            r, g = [], []
            for a, b in zip(fa[i], fb[j]):
                na, nb = np.linalg.norm(a), np.linalg.norm(b)
                if min(na, nb) < 3 * np.sqrt(len(a)):
                    continue                        # silence
                n = len(a)
                r.append(max(abs(np.dot(a[max(0, l):n + min(0, l)], b[max(0, -l):n + min(0, -l)]))
                             for l in range(-2, 3)) / (na * nb))
                g.append(20 * np.log10(na / nb))
            if r:
                like[i, j], level[i, j] = np.median(r), np.median(g)
    return like, level


def likeness(L, S, spots, w=4 * SR):
    """How alike two recordings' waveforms are at the given (s in S, s in L) spots: the peak of
    the normalised cross-correlation, 1.0 for the same signal. Returns (median likeness,
    median of index_L - index_S in seconds, refined) or (0, None)."""
    w = int(min(w, len(S["x"]), len(L["x"])))
    rho, dd = [], []
    for ts, tl in spots:
        s, i = int(ts * SR), int(tl * SR)
        s, i = s - min(0, i), max(0, i)
        if s < 0 or s + w > len(S["x"]) or i + w > len(L["x"]):
            continue
        a, b = S["x"][s:s + w].astype(np.float64), L["x"][i:i + w].astype(np.float64)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if min(na, nb) < 1e-4 * np.sqrt(w):
            continue
        up, m = 4, int(0.06 * SR) * 4
        r = np.fft.irfft(np.fft.rfft(b, 2 * w) * np.conj(np.fft.rfft(a, 2 * w)), 2 * w * up) * up
        r = np.concatenate([r[-m:], r[:m + 1]])
        k = int(np.argmax(r))
        rho.append(r[k] / (na * nb)); dd.append((i - s) / SR + (k - m) / (SR * up))
    return (float(np.median(rho)), float(np.median(dd))) if len(rho) >= 2 else (0.0, None)


def windows(lo, hi, cap):
    """Fine-pass windows over samples lo..hi: (length, starts). A long stretch gets 8 s windows
    end to end, at most cap of them; a short one gets shorter, overlapping windows, a dozen."""
    n, w = hi - lo, 8 * SR
    if n >= 12 * w:
        return w, lo + np.arange(0, n - w, max(w, (n - w) // cap))
    w = int(min(w, max(2 * SR, n // 2)))
    if n < w:
        return w, np.zeros(0, int)
    return w, lo + np.unique(np.linspace(0, n - w, 12).astype(int))


def fine(L, S, d, slope, cap=300):
    """Fine pass of the shorter recording S inside the longer L, near index_L = index_S * (1 + slope) + d.
    Returns (timestamps in S, delay to L) for the windows with a sharp match, or None."""
    lo = max(0, int(np.ceil(-d * SR / (1 + slope))))
    hi = min(len(S["x"]), int((len(L["x"]) / SR - d) / (1 + slope) * SR))
    if hi - lo < 2 * SR:
        return None
    w, starts = windows(lo, hi, cap)
    T, D, Q = refine(L["x"], S["x"], slope, d, w, starts)
    sel = Q > 7 if len(Q) else np.zeros(0, bool)
    if sel.sum() < 4:
        return None
    return T[sel] + S["t0"], D[sel] + L["t0"] - S["t0"]


def peaks(env_long, c, k=2):
    """The k best places of chunk c in env_long: [(index, score)], at least 1 s apart."""
    n = len(c)
    if n > len(env_long) or n < 50:
        return []
    cc = next(slide_over(env_long, n, [c]))
    out = []
    for _ in range(k):
        i = int(np.argmax(cc))
        out.append((i, float(cc[i])))
        cc[max(0, i - 100):i + 100] = -1
    return out


def rough(L, S, dense=False):
    """Rough match of the shorter recording S inside the longer L, from the sound envelopes.
    Result: ok, and index_L = index_S * (1 + slope) + d in seconds from each one's first sample;
    spots = places that matched; pts = fine points where the fine pass was already needed to
    tell a true match from a chance one (short clips, and matches few chunks agreed on)."""
    out = {"ok": False, "good": 0, "of": 0, "score": 0.0, "pts": None}
    nS = len(S["env"])
    if nS >= 120 * SR // HOP:                       # long: chunks of 30 s must agree
        pts = coarse(L["env"], S["env"], count=min(600, nS * HOP // SR // 10) if dense else 40)
        good = consensus(pts)
        out.update(good=len(good), of=len(pts))
        if len(good) < 3 or np.median([p[2] for p in good]) < 0.1:
            return out
        tc = np.array([p[0] for p in good]); dd = np.array([p[1] - p[0] for p in good])
        slope = np.polyfit(tc, dd, 1)[0] if np.ptp(tc) > 600 else 0.0
        slope = float(np.clip(slope, -MAX_PPM * 1e-6, MAX_PPM * 1e-6))
        lo = max(0.0, -float(np.median(dd)))
        hi = max(min(S["dur"], L["dur"] - float(np.median(dd))), lo + 1)
        bins = int(np.clip((hi - lo) / 30, 3, 10))
        out["spread"] = round(len({int(np.clip((p[0] + 15 - lo) / (hi - lo) * bins, 0, bins - 1)) for p in good}) / bins, 2)
        out.update(score=float(np.median([p[2] for p in good])), slope=slope, d=float(np.median(dd - slope * tc)),
                   spots=[(p[0] + 13, p[1] + 13) for p in good[::max(1, len(good) // 12)]])
        if len(good) < 5 or len(good) < 0.2 * len(pts) or out["score"] < 0.15:
            out["pts"] = fine(L, S, out["d"], slope, 60)       # few chunks agree: could be chance
            if out["pts"] is None:
                return out
    else:                                           # short: the fine pass decides between a few candidates
        half = nS // 2
        cands = []
        for a, b in [(0, nS)] + ([(0, half), (nS - half, nS)] if half >= 500 else []):
            cands += [((i - a) * HOP / SR, sc) for i, sc in peaks(L["env"], S["env"][a:b])]
        best = None
        for d, sc in sorted(cands, key=lambda c: -c[1]):
            if best and abs(d - best[1]) < 0.05:
                continue
            pts = fine(L, S, d, 0.0)
            if pts is None:
                continue
            f = fitted(*pts)
            kept = int(f["windows_used"].split("/")[0])
            if f["residual_ms"] < 5 and (best is None or kept > best[0]):
                best = (kept, d, sc, pts)
                if kept >= 8:
                    break
        if best is None:
            return out
        w = min(4.0, len(S["x"]) / SR / 2)
        out.update(score=best[2], slope=0.0, d=best[1], pts=best[3], good=best[0], of=12,
                   spots=[(t, t + best[1]) for t in np.linspace(0, len(S["x"]) / SR - w, 5)])
    out["ok"] = True
    out["overlap"] = float(min(L["dur"], out["d"] + S["dur"]) - max(0.0, out["d"]))
    return out


_N = []            # the recordings, for forked workers


def _rough_job(j):
    a, b, dense = j
    return rough(_N[a], _N[b], dense)


def _fine_job(j):
    a, b, d, slope, cap = j
    return fine(_N[a], _N[b], d, slope, cap)


def _like_job(j):
    a, b, spots = j
    return likeness(_N[a], _N[b], spots)


class Pairs:
    """Rough matches and fine fits between recordings, by index into _N."""

    def __init__(self, jobs, store=None):
        self.jobs, self.R, self.F, self.bad = jobs, {}, {}, set()       # bad: matches found to be false
        self.store, self.kept, self.new = store, {}, 0                  # matches of an earlier run, by the files they are of
        try:
            k = json.load(open(store)) if store else {}
            self.kept = k["pairs"] if k.get("v") == PAIRS_V else {}
        except (OSError, ValueError, KeyError):
            pass

    def key(self, kind, a, b):
        return f"{kind} {_N[a]['key']} {_N[b]['key']}"

    def remember(self):
        if self.store and self.new:
            os.makedirs(os.path.dirname(self.store), exist_ok=True)
            with open(f"{self.store}.{os.getpid()}.part", "w") as f:
                json.dump({"v": PAIRS_V, "pairs": self.kept}, f)
            os.replace(f"{self.store}.{os.getpid()}.part", self.store)
            self.new = 0

    def order(self, i, j):                          # (longer, shorter)
        return (i, j) if (len(_N[i]["x"]), -i) >= (len(_N[j]["x"]), -j) else (j, i)

    def rough_all(self, pairs, dense=False):
        todo = [self.order(i, j) for i, j in pairs]
        kind = "dense" if dense else "rough"
        ask = [(a, b) for a, b in todo if not self.store or self.key(kind, a, b) not in self.kept]
        got = dict(zip(ask, pmap(_rough_job, [(a, b, dense) for a, b in ask], self.jobs)))
        for a, b in todo:
            r = got.get((a, b))
            if r is None:
                r = dict(self.kept[self.key(kind, a, b)])
                r["pts"] = tuple(np.array(x) for x in r["pts"]) if r["pts"] else None
            elif self.store:
                self.kept[self.key(kind, a, b)] = {**r, "pts": [x.tolist() for x in r["pts"]] if r["pts"] else None}
                self.new += 1
            r["L"], r["S"] = a, b
            self.R[frozenset((a, b))] = r
            if r["pts"] is not None:
                self.F[frozenset((a, b))] = (r["pts"], 60)

    def edge(self, i, j):
        k = frozenset((i, j))
        r = self.R.get(k)
        return r if r and r["ok"] and k not in self.bad else None

    def fit_all(self, pairs, cap):
        """Fine points for pairs that have a rough match (kept; redone only for a larger cap)."""
        todo = []
        for i, j in pairs:
            k, e = frozenset((i, j)), self.edge(i, j)
            if e and k not in todo and (k not in self.F or (self.F[k][1] < cap and len(_N[e["S"]]["x"]) >= 120 * SR)):
                todo.append(k)
        name = lambda k: self.key(f"fine{cap}", self.R[k]["L"], self.R[k]["S"]) + f" {self.R[k]['d']:.3f}"
        for k in [k for k in todo if self.store and name(k) in self.kept]:
            p = self.kept[name(k)]
            self.F[k] = (tuple(np.array(x) for x in p) if p else None, cap)
            todo.remove(k)
        jobs = [(self.R[k]["L"], self.R[k]["S"], self.R[k]["d"], self.R[k]["slope"], cap) for k in todo]
        for k, pts in zip(todo, pmap(_fine_job, jobs, self.jobs)):
            self.F[k] = (pts, cap)
            if self.store:
                self.kept[name(k)] = [x.tolist() for x in pts] if pts else None
                self.new += 1

    def model(self, u, v):
        """Clock model t_v = rate * t_u + offset from the fine points of the pair, or None."""
        k = frozenset((u, v))
        if self.F.get(k, (None,))[0] is None:
            return None
        T, D = self.F[k][0]
        return fitted(T + D, -D) if self.R[k]["L"] == u else fitted(T, D)

    def rough_model(self, u, v):
        """The same from the rough match alone: good to about 20 ms."""
        e = self.edge(u, v)
        L, S = _N[e["L"]], _N[e["S"]]
        rate, off = 1 + e["slope"], L["t0"] + e["d"] - (1 + e["slope"]) * S["t0"]       # t_L = rate * t_S + off
        if e["L"] == u:
            rate, off = 1 / rate, -off / rate
        return {"ok": True, "offset": float(off), "rate": float(rate), "drift_ppm": round((rate - 1) * 1e6, 2),
                "residual_ms": 20.0, "windows_used": "0/0", "rough": True,
                "warnings": ["placed from the rough match only: good to about 20 ms"]}


def compose(m, via, v, ref):
    """Placement of u on the reference clock from t_v = m(t_u) and v's own placement."""
    rate = via["rate"] * m["rate"]
    out = {**m, "rate": rate, "offset": via["rate"] * m["offset"] + via["offset"],
           "drift_ppm": round((rate - 1) * 1e6, 2), "indirect": v != ref, "via": v if v != ref else None,
           "hops": via["hops"] + 1}
    if v != ref:
        out["residual_ms"] = round(float(np.hypot(m["residual_ms"], via["residual_ms"])), 3)
        out["warnings"] = m["warnings"] + [w for w in via["warnings"] if w not in m["warnings"]]
    return out


def place_all(ids, ref, P):
    """Place the recordings ids on ref's clock: directly where they share sound with it, else
    through the nearest placed recording that they do share sound with."""
    place = {ref: {"ok": True, "offset": 0.0, "rate": 1.0, "drift_ppm": 0.0, "residual_ms": 0.0,
                   "windows_used": "", "warnings": [], "indirect": False, "via": None, "hops": 0}}
    tried = set()
    while True:
        want = {}
        for u in ids:
            if u not in place:
                c = [(place[v]["hops"], -P.edge(u, v)["overlap"], v) for v in place
                     if P.edge(u, v) and (u, v) not in tried and not place[v].get("rough")]
                if c:
                    want[u] = min(c)[2]
        if not want:
            break
        P.fit_all(want.items(), 300)
        for u, v in want.items():
            tried.add((u, v))
            m = P.model(u, v)
            if m:
                e = P.edge(u, v)
                place[u] = {**compose(m, place[v], v, ref), "matched_chunks": f"{e['good']}/{e['of']}"}
    note_rates(place, ref)
    for u in ids:                                   # last resort: the rough match alone
        if u not in place:
            c = [(place[v]["hops"], -P.edge(u, v)["overlap"], v) for v in list(place) if P.edge(u, v) and not place[v].get("rough")]
            if c:
                v = min(c)[2]
                place[u] = compose(P.rough_model(u, v), place[v], v, ref)
    return place


def loop_checks(ids, ref, place, P, per=2):
    """For pairs of placed recordings, compare their direct fit with what their two placements
    say about the pair. Each recording is checked against the (at most) per others it shares
    the most sound with."""
    pairs = []
    good = [u for u in ids if u in place and u != ref and not place[u].get("rough")]
    for u in good:
        c = sorted((-P.edge(u, v)["overlap"], v) for v in good
                   if v != u and P.edge(u, v) and place[u]["via"] != v and place[v]["via"] != u)
        for _, v in c[:per]:
            if frozenset((u, v)) not in pairs:
                pairs.append(frozenset((u, v)))
    P.fit_all([tuple(k) for k in pairs], 100)
    out = []
    for k in pairs:
        e = P.R[k]
        s, l = e["S"], e["L"]
        m = P.model(s, l)
        row = {"a": _N[s]["files"][0]["file"], "b": _N[l]["files"][0]["file"], "ids": (s, l), "weak": is_weak(e)}
        if not m:
            out.append({**row, "ms": None, "note": "rough match only, no direct fit"})
            continue
        T = P.F[k][0][0]
        ts = np.array([T.min(), T.max()])
        direct = m["rate"] * ts + m["offset"]
        through = (place[s]["rate"] * ts + place[s]["offset"] - place[l]["offset"]) / place[l]["rate"]
        diff = (direct - through) * 1e3
        out.append({**row, "ms": round(float(np.abs(diff).max()), 3), "start_ms": round(float(diff[0]), 3),
                    "end_ms": round(float(diff[1]), 3), "shared_s": round(float(np.ptp(T)), 1)})
    return out


def pick_reference(ids, P):
    """The recording that shares sound with the most others. Among those within a tenth of the
    best count: one that spans the event (at least half as long as the longest) before a short
    one, a sound-only recording before a camera, then the most shared, then the best matches."""
    count = {u: sum(1 for v in ids if v != u and P.edge(u, v)) for u in ids}
    score = {u: sum(P.edge(u, v)["score"] for v in ids if v != u and P.edge(u, v)) for u in ids}
    best, longest = max(count.values(), default=0), max(_N[u]["dur"] for u in ids)
    key = lambda u: (_N[u]["dur"] >= longest / 2, bool(_N[u]["audio_only"]), count[u], round(score[u], 2), _N[u]["dur"], -u)
    ref = max((u for u in ids if count[u] >= best - best // 10), key=key)
    why = (f"shares sound with {count[ref]} of the {len(ids) - 1} other recordings"
           + (f" (the most is {best})" if count[ref] < best else "")
           + (", is a sound-only recording" if _N[ref]["audio_only"] else "")
           + f", {_N[ref]['dur'] / 60:.0f} min long")
    return ref, {"why": why, "candidates": [{"file": _N[u]["files"][0]["file"], "shares_sound_with": count[u],
                                            "sound_only": bool(_N[u]["audio_only"]), "minutes": round(_N[u]["dur"] / 60, 1),
                                            "match_score": round(score[u], 2)}
                                           for u in sorted(ids, key=key, reverse=True)[:6]]}


def components(ids, P):
    left, out = list(ids), []
    while left:
        comp, todo = [], [left.pop(0)]
        while todo:
            u = todo.pop()
            comp.append(u)
            for v in [v for v in left if P.edge(u, v)]:
                left.remove(v); todo.append(v)
        out.append(sorted(comp))
    return out


# ------------------------------------------------------------------ can a place be trusted?

LOOP_MS = 60.0     # two places of one recording further apart than this cannot both be right: sound paths in a room differ by less
CLOCK_S = 3.0      # a camera's own clock, read from its files, holds to this many seconds over a day


def taken_date(path, cf=None):
    """When the recording began by the camera's own clock, as written inside the file: seconds, or None.
    Camcorder transport streams (the camera's data block in the first picture), MP4 and MOV (movie
    header), broadcast WAV. The clock may be wrong by hours; what counts is that one camera's files
    share it. File dates on disk are not used: copying changes them."""
    import calendar, datetime, struct
    if cf and os.path.isfile(cf + ".date"):
        try:
            return json.load(open(cf + ".date"))
        except ValueError:
            pass
    t = None
    try:
        ext = os.path.splitext(path)[1].lower()
        with open(path, "rb") as f:
            if ext in (".mts", ".m2ts", ".m2t", ".ts"):
                b = f.read(192 * 8000)
                size, skip = (192, 4) if b[4:5] == b"G" and b[196:197] == b"G" else (188, 0)
                by_pid = {}
                for k in range(0, len(b) - size + 1, size):
                    p = b[k + skip:k + skip + 188]
                    if p[:1] != b"G":
                        break
                    at = 4 if p[3] & 0x20 == 0 else 5 + p[4]
                    if p[3] & 0x10 and at < 188:
                        by_pid.setdefault((p[1] & 0x1F) << 8 | p[2], []).append(p[at:])
                for parts in by_pid.values():
                    s = b"".join(parts)
                    k = s.find(b"MDPM")
                    if k >= 0:
                        s = s[k + 4:k + 300].replace(b"\0\0\3", b"\0\0")
                        tag = {s[1 + 5 * i]: s[2 + 5 * i:6 + 5 * i] for i in range(s[0]) if 6 + 5 * i <= len(s)}
                        d = [int(f"{x:02x}") for x in tag[0x18][1:] + tag[0x19]]
                        t = calendar.timegm((d[0] * 100 + d[1], d[2], d[3], d[4], d[5], d[6]))
                        break
            elif ext in (".mp4", ".mov", ".m4v", ".m4a", ".3gp"):
                end, at = os.path.getsize(path), 0
                while at < end and t is None:
                    f.seek(at); h = f.read(16)
                    if len(h) < 8:
                        break
                    n, kind = struct.unpack(">I4s", h[:8])
                    n = struct.unpack(">Q", h[8:16])[0] if n == 1 else n or end - at
                    if kind == b"moov":             # look inside it
                        at, end = at + 8, at + n
                        continue
                    if kind == b"mvhd":
                        f.seek(at + 8); m = f.read(12)
                        v = struct.unpack(">Q", m[4:12])[0] if m[0] == 1 else struct.unpack(">I", m[4:8])[0]
                        t = v - 2082844800 if v > 2082844800 else None          # counted from 1904
                        break
                    if n < 8:
                        break
                    at += n
            elif ext == ".wav":
                b = f.read(1 << 16); k = b.find(b"bext")
                if k >= 0:
                    d = re.match(rb"(\d{4}).(\d\d).(\d\d)(\d\d).(\d\d).(\d\d)", b[k + 8 + 320:k + 8 + 338])
                    t = calendar.timegm(tuple(map(int, d.groups()))) if d else None
    except (OSError, ValueError, KeyError, IndexError, struct.error):
        return None
    if cf:
        try:
            with open(cf + ".date", "w") as f:
                json.dump(t, f)
        except OSError:
            pass
    return t


def same_camera(infos):
    """Number the cameras, going by the files' names and the dates inside them: files of one folder
    named alike, numbered in the order they were taken, no two at the same time. Sets f["camera"]
    (None when there is no date to go by)."""
    kinds, n = {}, 0
    for f in infos:
        f["camera"] = None
        num = re.findall(r"\d+", stem(f["file"]))
        if f.get("taken") is not None and num:
            kinds.setdefault((os.path.dirname(f["file"]), re.sub(r"\d+", "#", base(f["file"]))), []).append((int(num[-1]) if len(num) == 1 else tuple(map(int, num)), f))
    for lst in kinds.values():
        lst.sort(key=lambda x: (x[0] if isinstance(x[0], tuple) else (x[0],), x[1]["file"]))
        last = None
        for k, f in lst:
            if last is not None:
                a, b = last[0] if isinstance(last[0], tuple) else (last[0],), k if isinstance(k, tuple) else (k,)
                if not (a[:-1] == b[:-1] and 0 < b[-1] - a[-1] <= 30 and f["taken"] >= last[1]["taken"] + last[1]["duration"] - 5):
                    last = None
            if last is None:
                n += 1
            f["camera"] = n
            last = (k, f)
    return n


def taken_start(n):
    """The camera's own clock at a recording's first sample, and which camera: (seconds, camera) or (None, None)."""
    for f in n["files"]:
        if f.get("camera") is not None:
            return f["taken"] - (f["t0"] - n["t0"]), f["camera"]
    return None, None


def matched_seconds(e):
    """How much sound a match rests on: the share of the shorter recording's pieces that agreed, times its length."""
    return e["good"] / max(e["of"], e["good"], 1) * _N[e["S"]]["dur"]


def is_weak(e):
    """Could this match be chance, or the same music played twice? Few pieces of the sound agreed, or they
    lie in one corner of the time both recordings ran ("spread": the share of that time they cover)."""
    if e is None:
        return True
    S = _N[e["S"]]
    if len(S["env"]) >= 120 * SR // HOP:
        could = e["of"] * min(1.0, e["overlap"] / S["dur"])          # pieces that lie inside the other recording at all
        return e["good"] < 5 or e["good"] < 0.2 * could or (e["score"] < 0.15 and e["good"] < 10) or matched_seconds(e) < 45 or e.get("spread", 1) < 0.5
    return e["good"] < 8


def start_of(p, n):
    return p["rate"] * n["t0"] + p["offset"]


def _witness_job(j):
    """Does v hear what u hears at the place u was given? (windows that agree, windows tried, ms apart)"""
    u, v, d, slope, flip = j                        # index_L = index_S * (1 + slope) + d
    L, S = (_N[v], _N[u]) if not flip else (_N[u], _N[v])
    lo = max(0, int(np.ceil(-d * SR / (1 + slope))))
    hi = min(len(S["x"]), int((len(L["x"]) / SR - d) / (1 + slope) * SR))
    if hi - lo < 4 * SR:
        return 0, 0, None
    w, starts = windows(lo, hi, 24)
    starts = starts[np.unique(np.linspace(0, len(starts) - 1, min(len(starts), 24)).astype(int))] if len(starts) else starts
    T, D, Q = refine(L["x"], S["x"], slope, d, w, starts)
    if not len(Q):
        return 0, 0, None
    off = D - (T * slope + d)
    sharp = off[Q > 7]
    if len(sharp) < 3:
        return 0, len(Q), None
    c = max(sharp, key=lambda x: (np.abs(sharp - x) < 0.01).sum())
    near = sharp[np.abs(sharp - c) < 0.01]
    at = np.flatnonzero((Q > 7) & (np.abs(off - c) < 0.01))
    bins = min(10, len(Q))
    if len(set(at * bins // len(Q))) <= 0.4 * bins:  # only in one corner of the time both were running
        return 0, len(Q), None
    return len(near), len(Q), float(np.median(near) * 1e3)


def witnesses(ids, ref, place, P, per=3):
    """For each placed recording: which others, not used to place it, hear the same sound at the same
    moment? {u: [(v, ms apart)]}, and {u: how many others were running and could have}."""
    todo = []
    span = {u: (start_of(place[u], _N[u]), start_of(place[u], _N[u]) + _N[u]["dur"]) for u in ids if u in place}
    for u in span:
        c = []
        for v in span:
            if v != u and v != place[u]["via"] and place[v]["via"] != u and not (place[u]["via"] is None and v == ref) and not (place[v]["via"] is None and u == ref):
                s = min(span[u][1], span[v][1]) - max(span[u][0], span[v][0])
                if s >= 5:
                    c.append((-s, v))
        for _, v in sorted(c)[:per]:
            L, S = P.order(u, v)
            slope = place[S]["rate"] / place[L]["rate"] - 1
            d = (start_of(place[S], _N[S]) - start_of(place[L], _N[L])) / place[L]["rate"]
            todo.append((S, L, d, slope, False, u))
    res = pmap(_witness_job, [j[:5] for j in todo], P.jobs)
    yes, asked = {u: [] for u in span}, {u: 0 for u in span}
    for j, (good, of, ms) in zip(todo, res):
        u, v = j[5], j[0] if j[1] == j[5] else j[1]
        asked[u] += of > 0
        if good >= 4 and good >= 0.3 * of and abs(ms) < LOOP_MS:
            yes[u].append((v, round(abs(ms), 2)))
    return yes, asked


def reach(ids, P, a, b):
    """The recordings that hang together with a through matches other than the one between a and b."""
    seen, todo = {a}, [a]
    while todo:
        u = todo.pop()
        for v in ids:
            if v not in seen and {u, v} != {a, b} and P.edge(u, v):
                seen.add(v)
                todo.append(v)
    return seen


def weak_bridges(ids, P):
    """Weak matches whose loss would split the group in two."""
    return [(a, b) for a in ids for b in ids if a < b and P.edge(a, b) and is_weak(P.edge(a, b)) and b not in reach(ids, P, a, b)]


def set_aside(P, aside, a, b, why):
    aside.append({"files": [_N[a]["files"][0]["file"], _N[b]["files"][0]["file"]], "why": why,
                  "matched_s": round(matched_seconds(P.edge(a, b)), 1)})
    P.bad.add(frozenset((a, b)))


def impossible(ids, P, clocks, aside):
    """One camera cannot have recorded one moment twice: drop matches between two recordings of one camera."""
    for i in ids:
        for j in ids:
            if i < j and P.edge(i, j) and clocks[i][1] is not None and clocks[i][1] == clocks[j][1]:
                set_aside(P, aside, i, j, "two recordings of one camera, made at different times by its own clock: what matched is "
                                          "the same sound heard twice (music, a video shown again) or chance")


def settle(ids, P, clocks, aside):
    """Place the recordings, then look for places that cannot be right, set aside the match that put
    them there, and place again until nothing contradicts anything. A wrong place is worse than none.
    Returns the groups as [(members, reference, why, place, loops, witnesses)]; the matches set aside
    are added to aside."""
    name = lambda u: base(_N[u]["files"][0]["file"])
    drop = lambda a, b, why: set_aside(P, aside, a, b, why)
    while True:                                     # ends: every turn but the last sets a match aside
        comps = sorted(components(ids, P), key=lambda c: -sum(_N[u]["dur"] for u in c))
        out, again = [], False
        for comp in comps:
            ref, why = pick_reference(comp, P)
            place = place_all(comp, ref, P)
            loops = loop_checks(comp, ref, place, P)
            link = lambda u: P.edge(u, place[u]["via"] if place[u]["via"] is not None else ref)
            # 1. a loop that does not close: one of its matches is false, most likely the one that rests on the least sound
            for l in sorted((l for l in loops if l["ms"] is not None and l["ms"] > LOOP_MS), key=lambda l: -l["ms"]):
                a, b = l["ids"]
                around = [(matched_seconds(e), e["L"], e["S"]) for e in [P.edge(a, b)] + [link(u) for u in (a, b) if u != ref]]
                s, x, y = min(around)
                drop(x, y, f"it does not fit the other matches: {name(a)}, {name(b)} and what placed them disagree by "
                           f"{l['ms'] / 1e3:.3g} s, and this match rests on the least sound ({s:.0f} s)")
                again = True
                break
            if again:
                break
            # 2. the camera's own clock, as its other recordings give it
            by_cam, off = {}, {}
            for u in comp:
                if u in place and clocks[u][1] is not None:
                    by_cam.setdefault(clocks[u][1], []).append((clocks[u][0] - start_of(place[u], _N[u]), u))
            # a weak match that alone holds two halves together, while a camera that is in both says they lie elsewhere
            bridges = []
            for a, b in weak_bridges(comp, P):
                half = reach(comp, P, a, b)
                shift = [(float(np.median([o for o, u in l if u in half]) - np.median([o for o, u in l if u not in half])), c)
                         for c, l in by_cam.items() if 0 < sum(u in half for _, u in l) < len(l)]
                if shift:
                    s = min(shift, key=lambda x: abs(x[0]))
                    bridges.append((a, b, s[0] if ref not in half else -s[0], s[1]))
            for a, b, s, c in bridges:
                same = [1 for x in bridges if x[:2] != (a, b) and x[3] != c and abs(x[2] - s) < CLOCK_S]
                if abs(s) > 10 and not same and not again:
                    drop(a, b, f"this weak match alone ties two parts of the event together, and by the cameras' own clocks those parts "
                               f"lie {abs(s):.0f} s from where it puts them")
                    again = True
            if again:
                break
            for lst in by_cam.values():
                for o, u in lst:
                    place[u]["clock_checked"] = sum(1 for p, v in lst if v != u and abs(p - o) < CLOCK_S)
                    sure = [p for p, v in lst if v != u and (v == ref or not is_weak(link(v)))]
                    m = max(sure, key=lambda x: sum(abs(x - y) < CLOCK_S for y in sure), default=None)
                    votes = sum(abs(m - y) < CLOCK_S for y in sure) if m is not None else 0
                    if votes >= 1 and abs(o - m) > 10 and place[u]["clock_checked"] < votes:
                        place[u]["clock_off_s"], off[u] = round(float(o - m), 1), (float(o - m), votes)
            for u, (o, votes) in off.items():
                # two cameras, each matched to the same recording by itself, and both off by the same: then that recording
                # was stopped for a while and went on in the same file, and both matches are right
                both = [v for v in off if clocks[v][1] != clocks[u][1] and place[v]["via"] == place[u]["via"] and abs(off[v][0] - o) < CLOCK_S]
                if u != ref and is_weak(link(u)) and votes >= 2 and not both and not again:
                    drop(u, place[u]["via"] if place[u]["via"] is not None else ref,
                         f"by its camera's own clock {name(u)} was recorded {abs(o):.0f} s {'later' if o > 0 else 'earlier'} than "
                         f"this match puts it ({votes} other recordings of that camera agree among themselves), and the match is weak")
                    again = True
                elif both:
                    place[u]["clock_checked"] = max(place[u]["clock_checked"], 1)
            if again:
                break
            # 3. a weak match that nothing else confirms
            yes, asked = witnesses(comp, ref, place, P)
            for u in comp:
                if u in place and u != ref and is_weak(link(u)) and not yes[u] and not place[u].get("clock_checked"):
                    e = link(u)
                    drop(e["L"], e["S"], f"a weak match ({e['good']} of {e['of']} pieces of the sound agreed) that no other recording "
                                         f"confirms" + (f", though {asked[u]} others were running then" if asked[u] else ""))
                    again = True
            if again:
                break
            out.append((comp, ref, why, place, loops, yes))
        if not again:
            return out
    return out


def trust(u, ref, place, yes, loops):
    """In words, how far a placement can be trusted: fields for the recording's entry."""
    p = place[u]
    if u == ref:
        return {}
    sure = [l for l in loops if u in l["ids"] and l["ms"] is not None and not l["weak"]]
    off = [l["ms"] for l in sure]
    by = [v for v, _ in yes.get(u, [])] + [v for l in sure for v in l["ids"] if v != u]
    ms = off + [m for _, m in yes.get(u, [])]
    out = {"confidence": "confirmed" if by or p.get("clock_checked") else "one match only",
           "confirmed_by": sorted({_N[v]["files"][0]["file"] for v in by}),
           "good_to_ms": round(float(max([p["residual_ms"]] + ([np.median(ms)] if ms else []))), 1) if by or not p.get("rough") else 20.0}
    if "clock_checked" in p:
        out["camera_clock"] = ("agrees" if p["clock_checked"] else f"off by {p['clock_off_s']:+.0f} s" if "clock_off_s" in p else "nothing to compare with")
    return out


def cmd_event(a):
    global _N
    files = gather(a.inputs)
    if not files:
        die("no sound or video files found")
    cache = a.cache or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "evsync")
    os.makedirs(cache, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        infos = list(ex.map(lambda f: analyse(f, cache, not a.no_decode, not a.cache_only), files))
    reused = sum(f["cached"] for f in infos)
    print(f"{len(infos)} files: {len(infos) - reused} decoded, {reused} from the cache ({cache})")
    if a.cache_only:
        for f in infos:
            if f["note"] and not f["cached"]:
                print(f"{base(f['file'])}: {f['note']}")
        return 0

    left_out, notes = [], {}                        # derived files; file -> why it has no place

    made_fit = {}                   # file left out -> (recording it was made from, its fit to that)

    def leave(f, why, of=None, **more):
        left_out.append({"file": f["file"], "why": why, **({"of": of["file"]} if of else {}), **more})
        f["out"] = True

    # files that cannot be placed by sound
    for f in infos:
        if f["note"]:
            notes[f["file"]] = f["note"]
    # the same file twice
    for i, f in enumerate(infos):
        for g in infos[:i]:
            if (not g.get("out") and len(f["mono"]) and f["size"] == g["size"] and len(f["mono"]) == len(g["mono"])
                    and np.array_equal(f["mono"], g["mono"])):
                leave(f, "the same file as another here (same size, same sound)", g)
                break

    # files of the same length to the sample, sound only: copies, single channels, or one recorder's files
    def same_length(f, g):
        sf, sg = f["audio"] or {}, g["audio"] or {}
        return (len(f["mono"]) and not f["video"] and not g["video"] and len(f["mono"]) == len(g["mono"])
                and sf.get("sample_rate") == sg.get("sample_rate") and sf.get("duration_ts") is not None
                and sf.get("duration_ts") == sg.get("duration_ts"))

    twins = []                                      # (f, g): same length, different sound: one recorder?
    live = [f for f in infos if not f.get("out") and not f["note"]]
    for i, f in enumerate(live):
        for g in live[:i]:
            if not same_length(f, g):
                continue
            like, level = channel_likeness(f["chan"], g["chan"])
            few, many = (f, g) if len(f["chan"]) <= len(g["chan"]) else (g, f)
            lk, lv = (like, level) if few is f else (like.T, -level.T)
            hit = lk.argmax(1)                      # for each channel of `few`, its best channel in `many`
            top = lk.max(1)
            if len(few["chan"]) < len(many["chan"]) and top.min() >= 0.98:
                if not few.get("out"):
                    leave(few, f"channel {', '.join(str(h + 1) for h in hit)} of another file saved as its own file "
                          f"(likeness {top.min():.3f})", many, likeness=round(float(top.min()), 4))
            elif len(few["chan"]) == len(many["chan"]) and len(set(hit)) == len(hit) and top.min() >= 0.9:
                db = float(np.median([lv[c, h] for c, h in enumerate(hit)]))
                # which one is the copy: the one whose name extends the other's, else the one an
                # encoding program wrote, else the newer
                if stem(few["file"]) != stem(many["file"]) and stem(few["file"]).startswith(stem(many["file"])):
                    copy, orig, how = few, many, "its name extends the other's"
                elif stem(many["file"]).startswith(stem(few["file"])) and stem(few["file"]) != stem(many["file"]):
                    copy, orig, how = many, few, "its name extends the other's"
                elif bool(few["encoder"]) != bool(many["encoder"]):
                    copy, orig, how = (few, many, "written by an encoding program") if few["encoder"] else (many, few, "written by an encoding program")
                else:
                    copy, orig = (few, many) if few["mtime"] >= many["mtime"] else (many, few)
                    how = "the newer file"
                if copy is many:
                    db = -db
                if not copy.get("out"):
                    lvl = f", {abs(db):.1f} dB {'louder' if db > 0 else 'quieter'}" if abs(db) > 0.2 else ", same level"
                    leave(copy, f"a processed copy of another file: the same sound{lvl} (likeness {top.min():.3f}; {how})",
                          orig, likeness=round(float(top.min()), 4), level_db=round(db, 2))
            else:
                twins.append((f, g))

    # recordings
    ok_files = [f for f in infos if not f.get("out") and (not f["note"] or f["start"] is not None)]
    nodes = []
    for fs in chains(ok_files):
        if all(f["note"] for f in fs):
            continue
        n = make_node(fs)
        if n["dur"] < 4:
            for f in fs:
                notes.setdefault(f["file"], "too short to place by its sound (under 4 s)")
        elif n["quiet"]:
            for f in fs:
                notes.setdefault(f["file"], "its sound track is silent")
        elif n["sparse"]:                           # a screen recording's own sound, for one
            for f in fs:
                notes.setdefault(f["file"], f"its sound track is empty but for {n['active']} s of its {n['dur'] / 60:.0f} min: "
                                            "too little to place it by")
        else:
            nodes.append(n)
    for f in infos:
        f.pop("mono", None)
    if not nodes:                                   # nothing to place: say why for each file, and stop
        cams = [{**{k: f[k] for k in ("file", "duration", "start", "video", "video_start", "audio_start", "audio", "encoder")},
                 "sync": {"ok": False, "reason": notes.get(f["file"], "no usable sound")}} for f in infos if not f.get("out")]
        with open(a.output, "w") as f:
            json.dump({"version": 2, "made_by": "evsync event", "reference": None, "reference_choice": None, "cameras": cams,
                       "recordings": [], "same_clock": [], "left_out": left_out, "groups": [],
                       "loops": {"checked": 0, "worst_ms": None, "worst": None, "median_ms": None, "all": []},
                       "cache": {"folder": os.path.abspath(cache), "decoded": len(infos) - reused, "reused": reused}}, f, indent=2)
        for c in cams:
            print(f"{base(c['file'])}: NOT PLACED - {c['sync']['reason']}")
        for l in left_out:
            print(f"left out: {base(l['file'])}: {l['why']}")
        print("no recording with usable sound; wrote", a.output)
        return 1
    _N = nodes
    node_of = {f["file"]: i for i, n in enumerate(nodes) for f in n["files"]}
    ids = list(range(len(nodes)))
    first = os.path.abspath(a.inputs[0])
    P = Pairs(a.jobs, os.path.join(cache, "pairs", f"{base(first)}.{hashlib.sha1(first.encode()).hexdigest()[:8]}.json"))
    print(f"{len(nodes)} recordings; matching every pair roughly")
    P.rough_all([(i, j) for i in ids for j in ids if i < j])
    P.remember()

    # one clock: tie[u] = (v, delta) means t_v = t_u + delta exactly
    tie, tie_why, gone = {}, {}, set()

    def root(u):
        d = 0.0
        while u in tie:
            u, d = tie[u][0], d + tie[u][1]
        return u, d

    # waveform copies among the pairs that match (the envelope score cannot tell: it halves when
    # two copies are half an envelope step apart)
    alike = [k for k, r in P.R.items() if r["ok"]]
    rho = dict(zip(alike, pmap(_like_job, [(P.R[k]["L"], P.R[k]["S"], P.R[k]["spots"]) for k in alike], a.jobs)))
    alike = [k for k in alike if rho[k][0] >= 0.8]
    P.fit_all([tuple(k) for k in alike], 60)
    copies = {}                                     # pair -> (likeness, index_L - index_S): same samples, same clock
    for k in alike:
        e = P.R[k]
        m = P.model(e["S"], e["L"])
        if m and abs(m["drift_ppm"]) < 1.0:
            copies[k] = rho[k]

    single = lambda u: len(nodes[u]["files"]) == 1
    enc_video = lambda u: single(u) and not nodes[u]["audio_only"] and (nodes[u]["files"][0]["encoder"] or "").lower().startswith("lav")
    # a clip and its sidecar sound file
    for k, (r, dd) in copies.items():
        e = P.R[k]
        for x, y in ((e["S"], e["L"]), (e["L"], e["S"])):
            X, Y = nodes[x], nodes[y]
            if not (single(x) and X["audio_only"] and not Y["audio_only"] and r >= 0.9 and x not in tie):
                continue
            delta = (Y["t0"] - X["t0"]) + (dd if x == e["S"] else -dd)          # t_Y - t_X
            f = min(Y["files"], key=lambda f: abs(f["t0"] - X["t0"] - delta))
            if f["video"] and abs(f["t0"] - X["t0"] - delta) < 0.05 and abs(sound_length(f) - X["dur"]) < 0.1:
                exact = abs(f["t0"] - X["t0"] - delta) < 0.0005
                tie[x] = (y, f["t0"] - X["t0"] if exact else delta)
                tie_why[x] = {"kind": "sidecar", "of": f["file"], "likeness": round(r, 4),
                              "why": f"the sound of {base(f['file'])} as a file of its own: same length, same samples "
                                     f"(likeness {r:.3f})" + ("" if exact else f", starting {abs(f['t0'] - X['t0'] - delta) * 1e3:.1f} ms off the clip's first sound")}
    # finished edits and other copies made by an encoding program
    projects = {d: [stem(n) for n in os.listdir(d) if os.path.splitext(n)[1].lower() in PROJECT_EXT]
                for d in {os.path.dirname(f["file"]) for f in infos} if os.path.isdir(d)}

    def partners(u):
        for k, (r, dd) in copies.items():
            if u in k:
                v = next(iter(k - {u}))
                if root(v)[0] != u and root(u)[0] != v:
                    yield r, v

    for u in ids:
        f = nodes[u]["files"][0]
        if enc_video(u):
            real = sorted(((r, v) for r, v in partners(u) if not enc_video(v)), reverse=True)
            named = [s for s in projects.get(os.path.dirname(f["file"]), []) if len(s) >= 3 and (stem(f["file"]).startswith(s) or s.startswith(stem(f["file"])))]
            if real:
                r, v = real[0]
                leave(f, f"a finished edit or copy: written by an encoding program ({f['encoder']}), and its sound is "
                         f"a copy of another recording's (likeness {r:.3f}, no drift)", nodes[v]["files"][0], likeness=round(r, 4))
                gone.add(u)
            elif named:
                leave(f, f"a finished edit: written by an encoding program ({f['encoder']}) and named after the project file "
                         f"{named[0]} beside it")
                gone.add(u)
    for u in ids:                                   # sound-only copies of part of another recording
        if u in gone or u in tie or not (single(u) and nodes[u]["audio_only"]):
            continue
        c = sorted(((r, v) for r, v in partners(u) if r >= 0.95 and v not in gone and v not in tie
                    and (len(nodes[v]["x"]), not nodes[v]["audio_only"]) > (len(nodes[u]["x"]), False)), reverse=True)
        if c:
            r, v = c[0]
            leave(nodes[u]["files"][0], f"a copy of part of another recording's sound (likeness {r:.3f}, no drift)",
                  nodes[v]["files"][0], likeness=round(r, 4))
            gone.add(u)
    # a sound-only file made from another's sound without being a plain copy of it (a mix of tracks,
    # say): it fits the other to a few hundredths of a millisecond with no drift, which two devices never do
    # The same holds for a video an encoding program wrote: a finished edit whose sound was mixed or cleaned.
    first_of = lambda w: nodes[w]["files"][0]
    tagged = lambda w: single(w) and not nodes[w]["audio_only"] and bool(first_of(w)["encoder"])      # any encoding program
    can_be_made = lambda w: single(w) and w not in tie and (nodes[w]["audio_only"] or tagged(w))
    one_length = {frozenset((node_of.get(f["file"]), node_of.get(g["file"]))) for f, g in twins}     # a recorder's own files: below
    made_pairs = []
    for u in ids:
        for v in ids:
            if (u != v and u not in gone and v not in gone and can_be_made(u) and P.edge(u, v)
                    and root(v)[0] != u and root(u)[0] != v             # not a clip and its own sidecar
                    and frozenset((u, v)) not in one_length and (v, u) not in made_pairs):
                made_pairs.append((u, v))
    P.fit_all(made_pairs, 60)
    for u, v in made_pairs:
        m = P.model(u, v)
        if u in gone or v in gone or not (m and m["drift_measured"] and abs(m["drift_ppm"]) < 0.5 and m["residual_ms"] < 0.05):
            continue
        # which one was made from the other: a video an encoding program wrote, else a file that can be a product
        # at all, else the one an encoding program wrote, else the one in a lossy format, else the shorter
        rank = lambda w: (tagged(w), can_be_made(w), bool(first_of(w)["encoder"]),
                          not ((first_of(w)["audio"] or {}).get("codec_name") or "").startswith("pcm"), -len(nodes[w]["x"]))
        made, src = (u, v) if rank(u) > rank(v) else (v, u)
        if not can_be_made(made):
            continue
        if tagged(made) and not nodes[src]["audio_only"] and single(src) and abs(nodes[made]["dur"] - nodes[src]["dur"]) < 1:
            leave(first_of(made), f"a copy made by an encoding program ({first_of(made)['encoder']}): the same length as the "
                                  f"clip it was made from, and its sound fits that clip's to {m['residual_ms']:.2f} ms with no "
                                  "drift, which two devices never do", first_of(src))
        elif tagged(made):
            leave(first_of(made), f"a finished edit or copy: written by an encoding program ({first_of(made)['encoder']}), and its "
                                  f"sound fits another recording's to {m['residual_ms']:.2f} ms with no drift, which two devices "
                                  "never do", first_of(src))
        else:
            leave(first_of(made), f"made from another recording's sound (a mix, a cut or a conversion): it fits that to "
                                  f"{m['residual_ms']:.2f} ms with no drift, which two devices never do", first_of(src))
        gone.add(made)
        made_fit[first_of(made)["file"]] = (src, P.model(made, src))
    for u in list(tie):                             # the sidecar of a file that was left out goes with it,
        w = tie[u][0]                               # unless that file was a copy of a clip: then it is that clip's
        src, m = made_fit.get(first_of(w)["file"], (None, None))
        if w in gone and m and src not in gone and not nodes[src]["audio_only"] and abs(m["rate"] - 1) < 1e-6:
            tie[u] = (src, tie[u][1] + m["offset"])
            tie_why[u] = {**tie_why[u], "of": first_of(src)["file"],
                          "why": tie_why[u]["why"] + f"; that file is a copy of {base(first_of(src)['file'])} and was left out"}
        elif w in gone:
            leave(nodes[u]["files"][0], "the sound file of a file that was left out", nodes[w]["files"][0])
            gone.add(u); del tie[u]

    # the files of one multi-track recorder: same length to the sample, and the fit agrees
    heard = {}                                      # (u, v) -> ms by which u hears the same sound after v
    cands = [(node_of[f["file"]], node_of[g["file"]]) for f, g in twins if f["file"] in node_of and g["file"] in node_of]
    cands = [(u, v) for u, v in cands if u not in gone and v not in gone and P.edge(u, v)]
    P.fit_all(cands, 60)
    for u, v in cands:
        m = P.model(u, v)
        if m and abs(m["drift_ppm"]) < 1.0 and abs(m["offset"]) < 0.05 and root(u)[0] != root(v)[0]:
            heard[(v, u)] = round(m["offset"] * 1e3, 3)
            ru, rv = root(u)[0], root(v)[0]
            n = lambda w: (sum(1 for z in ids if P.edge(w, z)), sum(P.edge(w, z)["score"] for z in ids if P.edge(w, z)), -w)
            lead, foll = (ru, rv) if n(ru) >= n(rv) else (rv, ru)
            tie[foll] = (lead, 0.0)
            tie_why[foll] = {"kind": "one recorder", "of": nodes[lead]["files"][0]["file"],
                             "why": f"same length to the sample as {base(nodes[lead]['files'][0]['file'])} and no drift against it: "
                                    "two files of one multi-track recorder, started together"}

    # reference
    leaders = [u for u in ids if u not in gone and u not in tie]
    for f in infos:
        f["taken"] = taken_date(f["file"], cache_file(cache, f["file"], os.stat(f["file"])))
    same_camera([f for f in infos if not f.get("out")])
    clocks = [taken_start(n) if u in leaders else (None, None) for u, n in enumerate(nodes)]
    aside = []
    impossible(leaders, P, clocks, aside)
    comps = sorted(components(leaders, P), key=lambda c: -sum(nodes[u]["dur"] for u in c))
    if len(comps) > 1 and not a.quick:              # look harder for links between the separate groups
        retry = [(u, v) for i, c in enumerate(comps) for d in comps[:i] for u in c for v in d
                 if min(len(nodes[u]["x"]), len(nodes[v]["x"])) >= 120 * SR]
        if retry:
            print(f"{len(comps)} groups share no sound; looking again at {len(retry)} pairs")
            P.rough_all(retry, dense=True)
            P.remember()
            comps = sorted(components(leaders, P), key=lambda c: -sum(nodes[u]["dur"] for u in c))
    shift, want = 0.0, None
    if a.ref:
        want = node_of.get(os.path.abspath(a.ref))
        if want is None or want in gone:
            die(f"--ref {a.ref}: not among the recordings that can be placed")
        want, shift = root(want)
    groups, place, loops, choice = [], {}, [], None
    settled = settle(leaders, P, clocks, aside)
    P.remember()
    if want is not None:
        settled.sort(key=lambda g: want not in g[0])
    for gi, (comp, ref, why, pl, lp, yes) in enumerate(settled):       # ref is the hub: every fit goes to it, or through it
        for u in pl:
            pl[u]["trust"] = trust(u, ref, pl, yes, lp)
        clock = ref
        if gi == 0 and want is not None and want != ref:
            # --ref names the clock to count on, not the hub: re-express every placement on it
            if want not in pl:
                die(f"--ref {a.ref}: could not be placed, so nothing can be counted from it")
            R = pl[want]
            for u, p in pl.items():
                if u == want:
                    continue
                p.update(rate=p["rate"] / R["rate"], offset=(p["offset"] - R["offset"]) / R["rate"])
                p["drift_ppm"] = round((p["rate"] - 1) * 1e6, 2)
                if u == ref:
                    p.update({k: R[k] for k in ("residual_ms", "windows_used", "warnings", "indirect", "via", "drift_measured",
                                                "matched_chunks", "rough") if k in R})
                else:
                    p.update(indirect=True, via=p["via"] if p["via"] is not None else ref, hops=p["hops"] + 1,
                             residual_ms=round(float(np.hypot(p["residual_ms"], R["residual_ms"])), 3))
            pl[ref]["trust"] = R["trust"]
            pl[want] = {"ok": True, "offset": 0.0, "rate": 1.0, "drift_ppm": 0.0, "residual_ms": 0.0, "windows_used": "",
                        "warnings": [], "indirect": False, "via": None, "hops": 0, "trust": {}}
            clock = want
            why = {"why": f"named with --ref; the fits go through {base(nodes[ref]['files'][0]['file'])}, which " + why["why"],
                   "hub": nodes[ref]["files"][0]["file"], "candidates": why["candidates"]}
        if gi == 0:
            choice, loops = {"file": nodes[clock]["files"][0]["file"], **why}, lp
        for u, p in pl.items():
            p["group"] = gi
            if gi == 0 and shift:                   # --ref named a file tied to the clock: count from that file
                p["offset"] -= shift
        place.update(pl)
        groups.append({"reference": nodes[clock]["files"][0]["file"], "ref": ref, "clock": clock, "members": comp, "loops": lp})
    for u in tie:                                   # tied files take their leader's clock exactly
        v, d = root(u)
        if v in place:
            p = place[v]
            place[u] = {**p, "offset": p["rate"] * d + p["offset"], "same_clock_as": tie_why[u]["of"], "tied": True}

    # recordings whose files disagree among themselves
    for u, p in place.items():
        n = nodes[u]
        k = frozenset((u, p.get("via") if p.get("via") is not None else groups[p["group"]]["ref"]))
        if len(n["files"]) > 1 and not p.get("tied") and P.F.get(k, (None,))[0] is not None and P.R[k]["S"] == u:
            T, D = P.F[k][0]
            m = P.model(u, next(iter(k - {u})))
            res = D - ((m["rate"] - 1) * T + m["offset"])
            for f in n["files"][1:]:
                before, after = res[(T < f["t0"]) & (T > f["t0"] - 300)], res[(T >= f["t0"]) & (T < f["t0"] + 300)]
                if len(before) >= 3 and len(after) >= 3 and abs(np.median(after) - np.median(before)) > 0.02:
                    p["warnings"] = p["warnings"] + [f"the clock steps by {(np.median(after) - np.median(before)) * 1e3:+.0f} ms "
                                                     f"where {base(f['file'])} begins: perhaps not one recording"]
    # a clock that wanders: no single rate follows it
    for u, p in place.items():
        v = p["via"] if p.get("via") is not None else groups[p["group"]]["ref"]
        k = frozenset((u, v))
        if u != v and not p.get("tied") and P.F.get(k, (None,))[0] is not None:
            T, D = P.F[k][0]
            m = P.model(P.R[k]["S"], P.R[k]["L"])
            res = D - ((m["rate"] - 1) * T + m["offset"])
            part = [res[x] for x in np.array_split(np.argsort(T), 12) if len(x) >= 4]
            med = [float(np.median(x)) for x in part]
            if len(med) == 12 and np.ptp(med) > 0.02 and np.median([np.median(np.abs(x - np.median(x))) for x in part]) < 0.3 * np.ptp(med):
                p["warnings"] = p["warnings"] + [f"its clock wanders against {base(nodes[v]['files'][0]['file'])}'s: up to {max(map(abs, med)) * 1e3:.0f} ms "
                                                 "early or late in places, which one steady rate cannot follow"]

    # what the cameras' own clocks say (they hold to about a second)
    def clock_zero(g):
        """{camera: what its clock showed at time 0 of group g}, from recordings that agree among themselves."""
        by = {}
        for u in groups[g]["members"]:
            if u in place and clocks[u][1] is not None:
                by.setdefault(clocks[u][1], []).append(clocks[u][0] - start_of(place[u], nodes[u]))
        return {c: float(np.median([x for x in v if abs(x - max(v, key=lambda y: sum(abs(y - z) < CLOCK_S for z in v))) < CLOCK_S]))
                for c, v in by.items()}

    zero0, by_clock = clock_zero(0), {}             # file -> about where it belongs on the event clock, by its camera's clock
    for gi, g in enumerate(groups[1:], 1):
        z = clock_zero(gi)
        s = [z[c] - zero0[c] for c in z if c in zero0]
        if s:
            g["by_clock"] = {"shift_s": round(float(np.median(s)), 1), "cameras": len(s), "agree_to_s": round(float(np.ptp(s)), 1),
                             "note": "by the cameras' own clocks, event time = this group's time + shift_s, to about a second: "
                                     "good enough to find the moment, not to line up sound or lips"}
    for f in infos:
        c = f.get("camera")
        if c in zero0 and not f.get("out"):
            by_clock[f["file"]] = f["taken"] - zero0[c]
    jumps = {}
    for u, p in place.items():
        if "clock_off_s" in p and not p["group"]:
            jumps.setdefault(round(p["clock_off_s"] / 6), []).append(u)
    for us in jumps.values():
        cams_ = {clocks[u][1] for u in us}
        for u in us:
            o = place[u]["clock_off_s"]
            place[u]["warnings"] = place[u]["warnings"] + [
                f"by its camera's own clock this was recorded {abs(o):.0f} s {'later' if o > 0 else 'earlier'} than its sound puts it, "
                "next to that camera's other recordings: " +
                (f"{len(cams_)} cameras say the same, so the recording the event is counted on was probably stopped for that long and went on "
                 "in the same file" if len(cams_) > 1 else "either the sound matched at a wrong place, or the recording the event is counted on "
                 "was stopped for that long")]

    # ------------------------------------------------------------------ write
    main_ref = nodes[groups[0]["clock"]]
    ref_file = main_ref["files"][0] if not a.ref else next(f for f in infos if f["file"] == os.path.abspath(a.ref))
    keep = ("file", "duration", "start", "video", "video_start", "audio_start", "audio", "encoder")
    cams, recs, order = [], [], []
    by_camera_clock = lambda f: {"start": round(by_clock[f["file"]], 1), "good_to_s": 1,
                                 "note": "not placed by sound; by its camera's own clock it began at about this event time"}
    order = [groups[0]["clock"]] + [u for u in ids if u != groups[0]["clock"]]
    if a.ref:
        order.sort(key=lambda u: node_of[os.path.abspath(a.ref)] != u)
    for u in order:
        n = nodes[u]
        if u in gone:
            continue
        p = place.get(u)
        first = n["files"][0]
        name = lambda v: nodes[v]["files"][0]["file"]
        if p is None:
            why = "shares no sound with any other recording here" if not tie.get(u) else "the recording it belongs to could not be placed"
            rec = {"files": [f["file"] for f in n["files"]], "ok": False, "reason": why}
        else:
            rec = {"files": [f["file"] for f in n["files"]], "ok": True,
                   **{k: p[k] for k in ("offset", "rate", "drift_ppm", "residual_ms", "windows_used", "warnings")},
                   "indirect": bool(p["indirect"]), "via": name(p["via"]) if p["via"] is not None else None,
                   "sound_only": bool(n["audio_only"])}
            for k in ("drift_measured", "matched_chunks", "same_clock_as", "rough"):
                if k in p:
                    rec[k] = p[k]
            rec.update(p.get("trust") or {})
            if p.get("rate_from") is not None and not p.get("drift_measured", True):
                rec["rate_from"] = name(p["rate_from"])
            gref = nodes[groups[p["group"]]["ref"]]["files"][0] if p["group"] else ref_file
            rec["clip_offset"] = clip_offset(rec, first, gref)
            rec["span"] = [rec["rate"] * n["t0"] + rec["offset"], rec["rate"] * (n["t0"] + n["dur"]) + rec["offset"]]
            if p["group"]:
                rec = {"files": rec["files"], "ok": False, "group": p["group"],
                       "reason": f"shares no sound with the reference or anything placed on it; see group {p['group']}",
                       "group_sync": {k: v for k, v in rec.items() if k not in ("files", "ok")}}
        for f in n["files"]:
            c = {**{k: f[k] for k in keep}, "sound_seconds": round(f["n"] / SR, 4)}
            if f.get("mix"):
                c["sound_mix"] = {**f["mix"], "note": mix_note(f["mix"])}
            if rec["ok"]:
                c["sync"] = {k: v for k, v in rec.items() if k not in ("files", "span", "sound_only")}
                c["sync"]["clip_offset"] = clip_offset(rec, f, ref_file)
                c["in_recording"] = {"index": len(recs), "rate": rec["rate"], "offset": rec["offset"],
                                     "clip_offset": c["sync"]["clip_offset"]}
                c["span"] = [rec["rate"] * f["t0"] + rec["offset"], rec["rate"] * (f["t0"] + sound_length(f)) + rec["offset"]]
            else:
                c["sync"] = {k: v for k, v in rec.items() if k != "files"}
                if f["file"] in by_clock:
                    c["by_camera_clock"] = by_camera_clock(f)
            cams.append(c)
        recs.append(rec)
    for f in infos:                                 # files that never became a recording
        if f["file"] not in node_of and not f.get("out"):
            cams.append({**{k: f[k] for k in keep}, "sync": {"ok": False, "reason": notes.get(f["file"], "no usable sound")}})
            if f["file"] in by_clock:
                cams[-1]["by_camera_clock"] = by_camera_clock(f)
    by_file = {f["file"]: f for f in infos}
    for l in left_out:                              # a file made from a placed recording has a place too, though it is not used
        src, m = made_fit.get(l["file"], (None, None))
        p = place.get(src) if src is not None and src not in gone else None
        kept, total = (int(x) for x in m["windows_used"].split("/")) if m else (0, 1)
        if m and p and not p["group"] and kept >= 0.9 * total:      # one stretch of the source, not pieces of it
            f = by_file[l["file"]]
            s = {"rate": p["rate"] * m["rate"], "offset": p["rate"] * m["offset"] + p["offset"]}
            l.update({k: f[k] for k in keep if k != "file"})
            l["in_recording"] = {**s, "clip_offset": clip_offset(s, f, ref_file)}
            l["place_note"] = ("where this file sits on the event clock, from its fit to the recording it was made from; "
                               "it was left out of everything else")
    same = []
    for u, (v, d) in tie.items():
        if u in gone:
            continue
        row = {"files": [nodes[root(u)[0]]["files"][0]["file"], nodes[u]["files"][0]["file"]], **tie_why[u]}
        for (x, y), ms in heard.items():
            if {x, y} == {u, v}:
                row["sound_delay_ms"] = ms if x == u else -ms
                row["sound_delay"] = (f"{base(nodes[x]['files'][0]['file'])} hears the same sound {abs(ms):.2f} ms "
                                      f"{'after' if ms > 0 else 'before'} {base(nodes[y]['files'][0]['file'])}: "
                                      f"about {abs(ms) / SOUND_MS_PER_M:.2f} m of extra path")
        same.append(row)
    done = [l["ms"] for l in loops if l["ms"] is not None]
    loops = [{k: v for k, v in l.items() if k not in ("ids", "weak")} for l in loops]
    worst = max((l for l in loops if l["ms"] is not None), key=lambda l: l["ms"], default=None)
    ev = {"version": 2,
          "model": "t_ref = rate * t_cam + offset, in each file's own timestamps; "
                   "t_ref_clip = rate * t_cam_clip + clip_offset, each clip counted from its first video frame",
          "made_by": "evsync event",
          "reference": ref_file["file"],
          "reference_choice": choice,
          "cameras": cams, "recordings": recs,
          "same_clock": same, "left_out": left_out,
          "groups": [{"index": i, "reference": g["reference"], "files": [f["file"] for u in g["members"] for f in nodes[u]["files"]],
                      "loops": {"checked": len([l for l in g["loops"] if l["ms"] is not None]),
                                "worst_ms": max([l["ms"] for l in g["loops"] if l["ms"] is not None], default=None)},
                      **({"by_clock": g["by_clock"]} if "by_clock" in g else {})}
                     for i, g in enumerate(groups)][1:],
          "matches_set_aside": aside,
          "loops": {"checked": len(done), "worst_ms": max(done, default=None), "worst": worst,
                    "median_ms": round(float(np.median(done)), 3) if done else None, "all": loops,
                    "note": "direct fit of a pair against the pair's two placements. A loop closes when the sound "
                            "comes from one place; a disagreement is an error of a fit, or sound that came from "
                            "somewhere else while the shorter recording ran. It never shows the steady delay of "
                            "sound across the room."},
          "limits": {"sound_ms_per_metre": round(SOUND_MS_PER_M, 3), "sound_ms_per_10_m": round(10 * SOUND_MS_PER_M, 1),
                     "note": "each recording is placed by when the sound reached its own microphone; a microphone "
                             "10 m further from the speaker is placed 29 ms late (about one video frame). "
                             "Not corrected: it needs the microphone positions. The loop check cannot see it."},
          "cache": {"folder": os.path.abspath(cache), "decoded": len(infos) - reused, "reused": reused}}
    try:                                            # picture offsets measured before are worked out again for the new placement
        old = json.load(open(a.output)).get("picture")
    except (OSError, ValueError, AttributeError):
        old = None
    if old and old.get("steps"):
        ev["picture"] = {k: old[k] for k in ("use", "steps", "own_delay_ms_given") if k in old}
        apply_picture(ev)
    with open(a.output, "w") as f:
        json.dump(ev, f, indent=2, default=float)

    # ------------------------------------------------------------------ report
    print(f"reference: {base(ref_file['file'])} ({choice['why']})")
    for r in recs:
        many = f" ({len(r['files'])} files to {base(r['files'][-1])})" if len(r["files"]) > 1 else ""
        label = base(r["files"][0]) + many
        if not r["ok"]:
            print(f"{label}: NOT PLACED - {r['reason']}")
            continue
        tag = ("same clock as " + base(r["same_clock_as"]) if r.get("same_clock_as")
               else "indirect, through " + base(r["via"]) if r["indirect"] else "")
        drift = (f"drift {r['drift_ppm']:+.1f} ppm" if not r.get("rate_from")
                 else f"drift not measured (too little shared sound; runs at the rate of {base(r['rate_from'])}, {r['drift_ppm']:+.1f} ppm)")
        print(f"{label}: clip offset {r['clip_offset']:+.4f} s, {drift}, residual {r['residual_ms']:.2f} ms"
              + (f", windows {r['windows_used']}" if r["windows_used"] else "") + (f" [{tag}]" if tag else "")
              + (f"; {r['confidence']}, good to {r['good_to_ms']:.0f} ms" if r.get("confidence") and not r.get("same_clock_as") else ""))
        for w in r["warnings"]:
            print("   warning:", w)
    for c in cams:
        if not c["sync"]["ok"] and c["file"] not in node_of:
            print(f"{base(c['file'])}: NOT PLACED - {c['sync']['reason']}")
    for c in cams:
        if c.get("sound_mix"):
            print(f"{base(c['file'])}: {c['sound_mix']['note']}")
    for s in same:
        print(f"same clock: {base(s['files'][1])} and {base(s['files'][0])}: {s['why']}" + (f". {s['sound_delay']}" if s.get("sound_delay") else ""))
    for l in left_out:
        print(f"left out: {base(l['file'])}: {l['why']}" + (f" [{base(l['of'])}]" if l.get("of") else "")
              + (f"; it sits at clip offset {l['in_recording']['clip_offset']:+.4f} s" if l.get("in_recording") else ""))
    for g in ev["groups"]:
        print(f"group {g['index']}: {len(g['files'])} files on a clock of their own, reference {base(g['reference'])}"
              + (f"; by the cameras' clocks its time 0 is at about {g['by_clock']['shift_s']:+.0f} s" if "by_clock" in g else ""))
    for s in aside:
        print(f"match set aside: {base(s['files'][0])} with {base(s['files'][1])}: {s['why']}")
    if worst:
        print(f"loops: {len(done)} checked, worst disagreement {worst['ms']:.2f} ms ({base(worst['a'])} with {base(worst['b'])}), "
              f"median {ev['loops']['median_ms']:.2f} ms")
    else:
        print("loops: none to check")
    print(f"known limit: sound takes {SOUND_MS_PER_M:.1f} ms per metre ({10 * SOUND_MS_PER_M:.0f} ms for 10 m); "
          "microphones at different distances are placed that far apart, and the loop check cannot see it")
    print("wrote", a.output)
    return 0 if all(c["sync"]["ok"] for c in cams) else 1


# ---------------------------------------------------------------------------------------------
# picture: how far each camera's pictures are from where its sound puts them
# ---------------------------------------------------------------------------------------------
GW, GH = 32, 18                                     # pictures are looked at as a grid of this many mean brightnesses

PICTURE_USE = ("event time at which to show the picture with the file's own timestamp t_cam: rate * t_cam + offset + "
               "picture.offset. A positive offset means: show this camera's pictures later than its sound puts them. It "
               "holds the time sound needs to reach the camera's microphone and any step between picture and sound made by "
               "the camera itself. To find the "
               "picture for event time t: t_cam = (t - offset - picture.offset) / rate. Cutting from camera A to camera B: "
               "use each camera's own picture.offset; only the difference between the two matters for a movement that runs "
               "on over the cut. The camera's own sound stays where it is (rate * t_cam + offset), and so does a mix made "
               "on the event clock.")


def pictures(f, t0=None, t1=None, every_field=False, threads=2):
    """Brightness grids of a file's pictures with the file's own timestamps: (times, grids).
    f is a camera's entry in the event file. every_field gives every field or frame; otherwise only the
    pictures others are built on are decoded (several a second), which is much quicker."""
    v, start = f["video"] or {}, f["start"] or 0.0
    order = v.get("field_order") or ""
    woven = order in ("tt", "bb", "tb", "bt")
    vf = ("separatefields," if every_field else f"field={'bottom' if order[0] == 'b' else 'top'},") if woven else ""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-loglevel", "info", "-threads", str(threads), "-copyts",
           "-fflags", "+igndts"]                    # after a seek ffmpeg can stamp pictures from decoding times otherwise
    if not every_field:
        cmd += ["-skip_frame", "noref"]
    if t0 is not None and t0 - start - 1.2 > 0:
        cmd += ["-ss", f"{t0 - start - 1.2:.3f}"]
    if t1 is not None:
        cmd += ["-t", f"{t1 - start - max(0.0, t0 - start - 1.2) + 0.5:.3f}"]
    sel = "1" if t0 is None else f"between(t,{t0:.4f},{t1:.4f})"
    cmd += ["-i", f["file"], "-map", "0:v:0", "-an", "-sn", "-dn",
            "-vf", f"{vf}select='{sel}',scale={GW}:{GH}:flags=area,format=gray,showinfo",
            "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    r = subprocess.run(cmd, capture_output=True)
    t = np.array([float(m) for m in re.findall(rb"showinfo.*? pts_time:\s*(-?[0-9.]+)", r.stderr)])
    g = np.frombuffer(r.stdout, np.uint8)
    n = min(len(t), len(g) // (GW * GH))
    return t[:n], g[:n * GW * GH].reshape(n, GW * GH).astype(np.float32)


def find_steps(t, g, hold=0.6):
    """Moments at which part of the picture changes at once and then stays: a slide change, a light.
    Returns [(time, size)], the largest first. A moving camera or a person walking by does not count:
    the changed part has to be still before and after."""
    out = []
    if len(t) < 8:
        return out
    c1, c2 = np.cumsum(np.vstack([np.zeros(g.shape[1]), g]), 0, dtype=np.float64), np.cumsum(np.vstack([np.zeros(g.shape[1]), g.astype(np.float64) ** 2]), 0)
    lo, hi = np.searchsorted(t, t - hold), np.searchsorted(t, t + hold, "right")
    size = np.zeros(len(t))
    gap = 1                                         # the picture in the middle may be half way
    for k in range(len(t)):
        a, b = (lo[k], k), (k + gap, hi[k])
        if a[1] - a[0] < 2 or b[1] - b[0] < 2 or t[k] - t[lo[k]] < 0.5 * hold or t[hi[k] - 1] - t[k] < 0.5 * hold:
            continue
        ma, mb = (c1[a[1]] - c1[a[0]]) / (a[1] - a[0]), (c1[b[1]] - c1[b[0]]) / (b[1] - b[0])
        va, vb = (c2[a[1]] - c2[a[0]]) / (a[1] - a[0]) - ma ** 2, (c2[b[1]] - c2[b[0]]) / (b[1] - b[0]) - mb ** 2
        d = np.abs(mb - ma)
        sel = (d > 5) & (d > 5 * np.sqrt(np.maximum(va, 0) + np.maximum(vb, 0)))
        if sel.sum() >= 4:
            size[k] = d[sel].sum()
    while size.max() > 0:
        k = int(np.argmax(size))
        near = np.abs(t - t[k]) < 1.5
        top = near & (size > 0.7 * size[k])
        out.append((float(t[top].mean()) if np.ptp(t[top]) < 0.5 else float(t[k]), float(size[k])))
        size[near] = 0
    return out


def step_time(t, g, about, hold=0.45):
    """When a step seen near `about` was half done, to a fraction of a picture: (time, how long it took) or None."""
    a, b = (t > about - 0.15 - hold) & (t < about - 0.15), (t > about + 0.15) & (t < about + 0.15 + hold)
    for _ in range(3):
        if a.sum() < 4 or b.sum() < 4:
            return None
        ma, mb = g[a].mean(0), g[b].mean(0)
        d = mb - ma
        sel = (np.abs(d) > 4) & (np.abs(d) > 4 * (g[a].std(0) + g[b].std(0)))
        if sel.sum() < 3:
            return None
        s = (g[:, sel] - ma[sel]) @ d[sel] / (d[sel] @ d[sel])      # 0 before, 1 after
        if np.abs(s[a]).max() > 0.2 or np.abs(s[b] - 1).max() > 0.2:
            return None
        at = lambda y: next((t[k] + (y - s[k]) / (s[k + 1] - s[k]) * (t[k + 1] - t[k])
                             for k in range(int(np.flatnonzero(a)[-1]), int(np.flatnonzero(b)[0])) if s[k] < y <= s[k + 1]), None)
        half, first, last = at(0.5), at(0.2), at(0.8)
        if half is None or first is None or last is None or not first <= last or last - first > 0.3:
            return None
        if abs(half - about) < 0.05:
            break
        about = half
        a, b = (t > about - 0.15 - hold) & (t < about - 0.15), (t > about + 0.15) & (t < about + 0.15 + hold)
    return float(half), float(last - first)


def event_time(c, t):
    return c["in_recording"]["rate"] * t + c["in_recording"]["offset"]


def file_at(rec, cams, t, margin=0.0):
    """The file of a recording that was running at event time t (and that much before and after), or None."""
    for f in rec["files"]:
        c = cams[f]
        lo, hi = (event_time(c, x) for x in ((c["video_start"] or 0.0), (c["video_start"] or 0.0) + c["duration"]))
        if lo + margin < t < hi - margin:
            return c
    return None


def cam_time(c, t):
    return (t - c["in_recording"]["offset"]) / c["in_recording"]["rate"]


def apply_picture(ev):
    """From the measured steps and the placement by sound: each camera's picture offset. Sets "picture"
    on the recordings and on their files. Steps are kept in the files' own timestamps, so this can be
    done again after the placement by sound has changed."""
    P = ev["picture"]
    cams = {c["file"]: c for c in ev["cameras"]}
    recs = [r for r in ev["recordings"] if r["ok"] and not r.get("sound_only")]
    at = {f: i for i, r in enumerate(recs) for f in r["files"]}
    D = {}
    for s in P["steps"]:
        i, j = at.get(s["a"]), at.get(s["b"])
        if i is None or j is None or i == j:
            continue
        ta, tb = event_time(cams[s["a"]], s["ta"]), event_time(cams[s["b"]], s["tb"])
        D.setdefault((i, j) if i < j else (j, i), []).append(((ta + tb) / 2, (ta - tb) * (1 if i < j else -1)))
    pairs, good = [], []
    for (i, j), v in sorted(D.items()):
        t, x = np.array(v).T                        # x: event time of the step in i minus in j = delay of j minus delay of i
        near = np.abs(x - max(x, key=lambda c: (np.abs(x - c) < 0.05).sum())) < 0.05      # where most of them agree
        mad = float(np.median(np.abs(x[near] - np.median(x[near]))) * 1.4826)
        m = float(np.median(x[near]))
        rng = np.random.default_rng(0)
        err = float(np.std([np.median(rng.choice(x[near], near.sum())) for _ in range(300)])) if near.sum() > 2 else 0.02
        err = max(err, 0.0167 / np.sqrt(12 * near.sum()))           # never better than the picture rate allows
        ok = bool(near.sum() >= 3 and near.sum() >= 0.6 * len(x) and err < 0.012)
        row = {"a": recs[i]["files"][0], "b": recs[j]["files"][0], "b_sound_later_than_a_ms": round(m * 1e3, 2),
               "spread_ms": round(mad * 1e3, 2), "error_ms": round(err * 1e3, 2), "steps": int(near.sum()), "of": len(x), "used": ok}
        if near.sum() >= 8 and np.ptp(t[near]) > 1200:
            p = np.polyfit(t[near], x[near], 1)
            row["change_over_time_ppm"] = round(float(p[0]) * 1e6, 2)
        pairs.append(row)
        if ok:
            good.append((i, j, m, err))
    # every pair gives a difference; together they give each camera's delay, up to one common amount
    left, comp = set(range(len(recs))), []
    while left:
        c, todo = set(), [left.pop()]
        while todo:
            u = todo.pop(); c.add(u)
            for i, j, _, _ in good:
                for x, y in ((i, j), (j, i)):
                    if x == u and y in left:
                        left.discard(y); todo.append(y)
        comp.append(sorted(c))
    comp.sort(key=lambda c: (len(c) > 1, sum(recs[u]["span"][1] - recs[u]["span"][0] for u in c)), reverse=True)
    for r in recs:
        why = ("no step of the picture (a slide change, a light) was found that this camera and another both show clearly"
               if not any(r["files"][0] in (p["a"], p["b"]) for p in pairs) else
               "too few steps of its picture agree with those of a camera that could be measured")
        r["picture"] = {"measured": False, "offset": None, "reason": why}
    # cameras that were compared with each other, directly or through a third, share a zero; others have one of their own
    P["zeros"] = []
    for main in (c for c in comp if len(c) > 1):
        g = [e for e in good if e[0] in main]
        A, y = np.zeros((len(g) + 1, len(main))), np.zeros(len(g) + 1)
        for k, (i, j, m, err) in enumerate(g):
            A[k, main.index(j)], A[k, main.index(i)], y[k] = 1 / err, -1 / err, m / err
        A[-1, 0] = 1.0
        x = np.linalg.lstsq(A, y, rcond=None)[0]
        err = {u: min(e[3] for e in g if u in e[:2]) for u in main}
        sure = [u for u in main if err[u] < 0.005] or main
        z = min(sure, key=lambda u: x[main.index(u)])
        x = x - x[main.index(z)]
        own = P.get("own_delay_ms_given", {})
        known = [(f, ms) for f, ms in own.items() if at.get(f) in main]
        base_ms = known[0][1] - x[main.index(at[known[0][0]])] * 1e3 if known else 0.0
        P["zeros"].append({"file": recs[z]["files"][0], "for": [recs[u]["files"][0] for u in main], "own_delay_ms": round(float(base_ms), 2) if known else None,
                     "note": ("the delay of its own sound was worked out from the distance given for "
                              f"{base(known[0][0])}" if known else
                              "the camera whose sound came soonest after its pictures. Its own delay cannot be seen from pictures "
                              "alone and is taken as 0, so every offset here is too small by the time sound needed from the "
                              f"speaker to this camera's microphone: {SOUND_MS_PER_M:.1f} ms per metre. Give --distance to add it")})
        for u in main:
            mine = [e for e in g if u in e[:2]]
            rows = [p for p in pairs if p["used"] and recs[u]["files"][0] in (p["a"], p["b"])]
            best = min(rows, key=lambda p: p["error_ms"])
            recs[u]["picture"] = {"measured": True, "offset": round(float(x[main.index(u)]) + base_ms / 1e3, 5), "zero": u == z,
                                  "spread_ms": best["spread_ms"], "error_ms": round(min(e[3] for e in mine) * 1e3, 2),
                                  "steps": sum(p["steps"] for p in rows),
                                  "against": [p["b"] if p["a"] == recs[u]["files"][0] else p["a"] for p in rows],
                                  "how": "steps of brightness (slide changes, lights) that two cameras both show, timed to a "
                                         "fraction of a picture in each, on the clock set by sound"}
            if abs(x[main.index(u)]) > 0.15:
                recs[u]["picture"]["warning"] = ("more than sound can explain in a room (50 m): this camera may record picture and "
                                                 "sound out of step, or a recording may be in the wrong place")
    P["zero"] = P["zeros"][0] if P["zeros"] else None
    for r in recs:
        for f in r["files"]:
            cams[f]["picture"] = dict(r["picture"])
    P["pairs"] = pairs
    return ev


def cmd_picture(a):
    ev = json.load(open(a.event))
    if ev.get("made_by") != "evsync event":
        die(f"{a.event} was not written by \"evsync.py event\"")
    cams = {c["file"]: c for c in ev["cameras"]}
    recs = [r for r in ev["recordings"] if r["ok"] and not r.get("sound_only") and cams[r["files"][0]].get("in_recording")]
    given = {}
    for name, metres in a.distance or []:
        hit = [f for f in cams if base(f) == name or f == os.path.abspath(name)]
        if len(hit) != 1:
            die(f"--distance {name}: {'no such file' if not hit else 'more than one file of that name'} in {a.event}")
        given[hit[0]] = float(metres) * SOUND_MS_PER_M
    old = ev.get("picture") or {}
    P = ev["picture"] = {"use": PICTURE_USE, "steps": [], "own_delay_ms_given": given or old.get("own_delay_ms_given", {})}
    out = a.output or a.event
    half = {"steps": [], "pairs": []}               # what a run that was cut off had measured, or one still going
    try:
        half = json.load(open(out + ".steps"))
    except (OSError, ValueError):
        pass
    if a.again and (half["steps"] or old.get("steps")):
        P["steps"] = half["steps"] or old["steps"]
    else:
        from concurrent.futures import ThreadPoolExecutor
        ex = ThreadPoolExecutor(max(1, a.jobs // 2))
        shared = lambda i, j: min(recs[i]["span"][1], recs[j]["span"][1]) - max(recs[i]["span"][0], recs[j]["span"][0])
        order = sorted(range(len(recs)), key=lambda u: recs[u]["span"][0] - recs[u]["span"][1])
        looked, seen = {}, {}                       # recording -> stretches of event time looked at; its steps

        def look(i, lo, hi, minutes):
            """Find the steps camera i shows between lo and hi, in at most so many minutes of it, spread out."""
            n = max(1, int(np.ceil((hi - lo) / 300)))
            want = max(1, int(round(minutes / 5)))
            parts = [(lo + k * (hi - lo) / n, lo + (k + 1) * (hi - lo) / n) for k in range(n)]
            parts = [parts[k] for k in sorted({int(x) for x in np.linspace(0, n - 1, min(n, want)).round()})]
            jobs = []
            for p, q in parts:
                if any(x <= p + 1 and q - 1 <= y for x, y in looked.get(i, [])):
                    continue
                looked.setdefault(i, []).append((p, q))
                for f in recs[i]["files"]:
                    c = cams[f]
                    s, e = max(p, event_time(c, c["video_start"] or 0.0)), min(q, event_time(c, (c["video_start"] or 0.0) + c["duration"]))
                    if e - s > 3:
                        jobs.append((c, cam_time(c, s), cam_time(c, e)))
            for (c, _, _), (t, g) in zip(jobs, ex.map(lambda j: pictures(*j), jobs)):
                seen.setdefault(i, []).extend((event_time(c, x), size) for x, size in find_steps(t, g))

        def measure_pair(i, j, source):
            """Time the largest steps camera `source` showed in both cameras."""
            lo, hi = max(recs[i]["span"][0], recs[j]["span"][0]), min(recs[i]["span"][1], recs[j]["span"][1])
            st = []
            for s in sorted((s for s in seen.get(source, []) if lo + 1 < s[0] < hi - 1), key=lambda s: -s[1]):
                if len(st) < a.steps and not any(abs(s[0] - h[0]) < 1 for h in st):
                    st.append(s)

            def one(s):
                ca, cb = file_at(recs[i], cams, s[0], 0.9), file_at(recs[j], cams, s[0], 0.9)
                if not ca or not cb:
                    return None
                r = []
                for c in (ca, cb):
                    at = cam_time(c, s[0])
                    t, g = pictures(c, at - 1.0, at + 1.0, every_field=True)
                    near = find_steps(t, g, 0.4)
                    x = next((y for y in (step_time(t, g, n[0]) for n in near[:3]) if y), None)
                    if not x:
                        return None
                    r.append(x)
                return {"a": ca["file"], "ta": round(r[0][0], 5), "b": cb["file"], "tb": round(r[1][0], 5),
                        "took_ms": [round(r[0][1] * 1e3, 1), round(r[1][1] * 1e3, 1)]}
            got = []
            for k in range(0, len(st), 12):         # the clearest first; enough is enough
                got += [s for s in ex.map(one, st[k:k + 12]) if s]
                if len(got) >= 24:
                    return got, k + 12
            return got, len(st)

        todo = []
        for j in order:
            others = sorted((i for i in order if i != j and shared(i, j) > 5 and frozenset((i, j)) not in map(frozenset, todo)), key=lambda i: -shared(i, j))
            todo += [(i, j) for i in others[:a.partners]]
        P["steps"] = half["steps"]
        for i, j in sorted(todo, key=lambda p: -shared(*p)):
            names = [recs[i]["files"][0], recs[j]["files"][0]]
            if names not in half["pairs"]:
                lo, hi = max(recs[i]["span"][0], recs[j]["span"][0]), min(recs[i]["span"][1], recs[j]["span"][1])
                got, of = [], 0
                for src in sorted((i, j), key=lambda u: recs[u]["span"][0] - recs[u]["span"][1]):
                    look(src, lo, hi, a.minutes)
                    g, n = measure_pair(i, j, src)
                    got += [s for s in g if not any(s["a"] == h["a"] and abs(s["ta"] - h["ta"]) < 0.5 for h in got)]; of += n
                    if len(got) >= 10:
                        break
                print(f"{base(names[0])} and {base(names[1])}: {len(got)} steps timed in both, of {of} found in one", flush=True)
                P["steps"] += got
                half["pairs"].append(names)
                with open(out + ".steps.part", "w") as f:
                    json.dump(half, f)
                os.replace(out + ".steps.part", out + ".steps")
    apply_picture(ev)
    with open(out + ".part", "w") as f:
        json.dump(ev, f, indent=2, default=float)
    os.replace(out + ".part", out)
    if not a.again and os.path.exists(out + ".steps"):
        os.remove(out + ".steps")
    for p in P["pairs"]:
        print(f"{base(p['b'])} against {base(p['a'])}: {p['b_sound_later_than_a_ms']:+.1f} ms, spread {p['spread_ms']:.1f}, "
              f"error {p['error_ms']:.1f} ms, {p['steps']} of {p['of']} steps" + ("" if p["used"] else " (not used)")
              + (f", changing by {p['change_over_time_ppm']:+.1f} ppm" if "change_over_time_ppm" in p else ""))
    for r in recs:
        q = r["picture"]
        print(f"{base(r['files'][0])}: " + (f"show its pictures {q['offset'] * 1e3:+.1f} ms from where its sound puts them (+/- {q['error_ms']:.1f})"
                                            + (" [the zero]" if q["zero"] else "") if q["measured"] else f"picture offset not measured: {q['reason']}"))
    print("wrote", out)
    return 0 if any(r["picture"]["measured"] for r in recs) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("event"); s.add_argument("inputs", nargs="+", metavar="FILE_OR_FOLDER")
    s.add_argument("-o", "--output", default="event.json")
    s.add_argument("--cache", help="folder for the decoded sound (default ~/.cache/evsync)")
    s.add_argument("--cache-only", action="store_true", help="decode into the cache and stop")
    s.add_argument("--no-decode", action="store_true", help="use only what is in the cache; never read a source")
    s.add_argument("--ref", help="count event time on this file's clock (the fits still go through the recording chosen automatically)")
    s.add_argument("--quick", action="store_true", help="do not look again for links between groups that share no sound")
    s.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1), help="processes (default: up to 8)")
    s.set_defaults(fn=cmd_event)
    s = sub.add_parser("picture"); s.add_argument("event", help="the file \"evsync.py event\" wrote")
    s.add_argument("-o", "--output", help="write here instead of into the event file itself")
    s.add_argument("--distance", nargs=2, action="append", metavar=("FILE", "METRES"),
                   help="how far the speaker (or the loudspeaker heard there) is from this camera's microphone")
    s.add_argument("--again", action="store_true", help="do not look at pictures again: work from the steps already in the file")
    s.add_argument("--minutes", type=float, default=20, help="how much of each camera to look through for steps (default 20)")
    s.add_argument("--steps", type=int, default=40, help="most steps to time per pair of cameras (default 40)")
    s.add_argument("--partners", type=int, default=2, help="compare each camera with this many others (default 2)")
    s.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1), help="threads (default: up to 8)")
    s.set_defaults(fn=cmd_picture)
    s = sub.add_parser("scan"); s.add_argument("ref"); s.add_argument("cams", nargs="+")
    s.add_argument("-o", "--output", default="event.json"); s.set_defaults(fn=cmd_scan)
    s = sub.add_parser("align"); s.add_argument("cam"); s.add_argument("ref"); s.add_argument("output")
    s.set_defaults(fn=cmd_align)
    a = p.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
