# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic talks with known offsets, drifts and delays; flashes and slide changes check the pictures.

  test_evsync.py          all parts, side by side
  test_evsync.py PART     one part: late, early, event, odd, picture, trust
"""
import json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
from scipy.io import wavfile
S = 16000; rng = np.random.default_rng(1); here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tool = [sys.executable, os.path.join(here, "evsync.py")]
sys.path.insert(0, here); import evsync
bad = 0

def check(ok, what):
    global bad
    bad += not ok; print("PASS" if ok else "FAIL", what, flush=True)


def speech(sec):                      # syllable-gated band noise + pitch, with pauses
    n = sec * S; g = np.zeros(n); i = 0
    while i < n:
        L = int(rng.uniform(.08, .3) * S); m = min(L, n - i)
        g[i:i+m] = (np.hanning(L) * rng.uniform(.3, 1))[:m]
        i += L + int((rng.uniform(.02, .1) if rng.random() < .9 else rng.uniform(.4, 1.5)) * S)
    f0 = 120 + 20*np.interp(np.arange(n), np.arange(0, n, S//2), rng.standard_normal(len(range(0, n, S//2))))
    x = np.sign(np.sin(2*np.pi*np.cumsum(f0)/S))*.5 + rng.standard_normal(n)*.5
    return sosfilt(butter(2, [150, 4000], "bandpass", fs=S, output="sos"), x) * g

def room(x, rt, snr):                 # exponential reverb tail + noise
    h = rng.standard_normal(int(rt*S)) * np.exp(-6.9*np.arange(int(rt*S))/(rt*S)) * .06; h[0] = 1
    y = fftconvolve(x, h)[:len(x)]
    return y + rng.standard_normal(len(y)) * y.std() * 10**(-snr/20)

def make(name, y, flashes, dur, fps):
    y = y / abs(y).max() * .8
    wavfile.write(f"{D}/{name}.wav", S, (y*32767).astype(np.int16))
    en = "+".join(f"between(t,{f:.5f},{f+.2:.5f})" for f in flashes) or "0"
    subprocess.run(["ffmpeg","-v","error","-y","-f","lavfi","-i",f"color=gray:s=160x90:r={fps}:d={dur}",
        "-i",f"{D}/{name}.wav","-vf",f"drawbox=c=white:t=fill:enable='{en}'","-c:v","libx264","-preset","ultrafast",
        "-c:a","aac","-shortest",f"{D}/{name}.mp4"], check=True)

def flash_times(p, fps):
    b = subprocess.run(["ffmpeg","-v","error","-i",p,"-vf","scale=1:1,format=gray","-f","rawvideo","-"],capture_output=True).stdout
    v = np.frombuffer(b, np.uint8) > 180
    return np.flatnonzero(v[1:] & ~v[:-1]) / fps + 1/fps

bx = ["-fflags", "+bitexact"]                                  # camera-like: no encoding-program tag
def clip(path, y, dur, extra=()):
    w = f"{D}/{os.path.basename(path)}.tmp.wav"
    wavfile.write(w, S, (y/abs(y).max()*.8*32767).astype(np.int16))
    subprocess.run(["ffmpeg","-v","error","-y","-f","lavfi","-i",f"color=gray:s=160x90:r=10:d={dur}","-i",w,
        "-c:v","libx264","-preset","ultrafast","-c:a","aac","-shortest",*extra,path], check=True)
def heard(start, dur, ppm, rt, snr, src=None):   # a camera's sound: event time = (1 + ppm)*t_cam + start
    src = truth if src is None else src
    return room(np.interp(((1 + ppm*1e-6)*np.arange(int(dur*S))/S + start)*S, np.arange(len(src)), src), rt, snr)

ev = np.array([200., 600., 1000., 1150.]); refdur = 1200

def cameras(which):                   # one camera late, one early; its clock runs fast or slow
    for name, start, ppm, snr, fps in which:
        # camera sees event time t_ref = rate*t_cam + start
        rate = 1 + ppm*1e-6; dur = 1000
        src = truth if start >= 0 else np.concatenate([speech(100), truth])
        pad = 0 if start >= 0 else 100
        tc = np.arange(dur*S)/S
        y = np.interp((rate*tc + start + pad)*S, np.arange(len(src)), src)
        fl = [(e-start)/rate for e in ev if 0 < (e-start)/rate < dur-1]
        make(name, room(y, .9, snr), fl, dur, fps)
        subprocess.run(tool+["scan",f"{R}/ref.mp4",f"{D}/{name}.mp4","-o",f"{D}/e.json"], check=True)
        s = json.load(open(f"{D}/e.json"))["cameras"][1]["sync"]
        err = max(abs(s["rate"]*t+s["offset"]-(rate*t+start)) for t in (0, dur))*1e3
        subprocess.run(tool+["align",f"{D}/{name}.mp4",f"{R}/ref.mp4",f"{D}/{name}_al.mkv"], check=True)
        a, r = flash_times(f"{D}/{name}_al.mkv", 30000/1001), flash_times(f"{R}/ref.mp4", 30000/1001)
        fe = max(min(abs(r-t)) for t in a)*1e3 if len(a) == len(fl) else 1e9
        subprocess.run(tool+["scan",f"{R}/ref.mp4",f"{D}/{name}_al.mkv","-o",f"{D}/e2.json"], check=True)
        s2 = json.load(open(f"{D}/e2.json"))["cameras"][1]["sync"]
        ok = err < 5 and fe < 50 and abs(s2["offset"]) < .005 and abs(s2["drift_ppm"]) < 5
        check(ok, f"{name}: worst timing error {err:.2f} ms, flashes {len(a)}/{len(fl)} worst {fe:.1f} ms\n")

def part_late():
    cameras([("late", 137.437, 85, 5, "25")])
    # One recording split into files by the camera: timestamps run on, so it is fitted as one clock.
    os.mkdir(f"{D}/c")
    subprocess.run(["ffmpeg","-v","error","-y","-i",f"{D}/late.mp4","-c","copy","-f","segment","-segment_time","350",
        "-segment_format","mpegts","-reset_timestamps","0",f"{D}/c/part%d.ts"], check=True)
    parts = sorted(os.listdir(f"{D}/c"))
    subprocess.run(tool+["scan",f"{R}/ref.mp4"]+[f"{D}/c/{p}" for p in parts]+["-o",f"{D}/e4.json"], check=True)
    j = json.load(open(f"{D}/e4.json")); r = j["recordings"]
    v0 = j["cameras"][1]["video_start"]       # the files keep their own timestamps: this one is t = 0 of late.mp4
    err = max(abs(r[0]["rate"]*(t + v0) + r[0]["offset"] - ((1 + 85e-6)*t + 137.437)) for t in (0, 1000))*1e3
    ok = len(parts) == 3 and len(r) == 1 and len(r[0]["files"]) == 3 and err < 2 and abs(r[0]["clip_offset"] - 137.437) < .002
    check(ok, f"split recording: {len(r)} recording of {len(r[0]['files'])} files, "
          f"drift {r[0]['drift_ppm']:+.1f} ppm (true +85), worst timing error {err:.2f} ms\n")

    # The same grouping on made-up numbers: a file with no usable sound is still placed by its
    # neighbours, and a file that only looks like the next one (its clock disagrees) is kept apart.
    p, q, tt = 85e-6, 137.437, np.arange(4., 346., 8.)
    alone = {"ok": True, "offset": q, "rate": 1 + p, "drift_ppm": 85., "residual_ms": 0., "windows_used": "43/43", "warnings": []}
    cams = [{"file": f"/x/a{k}.ts", "start": 1. + 350*k, "audio_start": 1. + 350*k, "duration": 350., "sync": dict(alone)} for k in range(3)]
    cams[1]["sync"] = {"ok": False, "reason": "no consistent audio match with the reference", "matched_chunks": "0/40"}
    cams.append({"file": "/x/b.ts", "start": 1051., "audio_start": 1051., "duration": 100., "sync": {**alone, "offset": 5.}})
    pts = {c["file"]: (tt + c["start"], p*(tt + c["start"]) + q) for c in cams}
    pts["/x/a1.ts"] = None
    r = evsync.recordings(cams, pts, {})
    ok = ([len(x["files"]) for x in r] == [3, 1] and r[0]["ok"] and abs(r[0]["drift_ppm"] - 85) < .01 and abs(r[0]["offset"] - q) < 1e-6
          and abs(cams[1]["in_recording"]["clip_offset"] - ((1 + p)*351 + q)) < 1e-6 and cams[3]["in_recording"]["index"] == 1)
    check(ok, "silent file placed by its recording, look-alike kept apart")


def part_early():
    cameras([("early", -60.21, -120, 0, "30000/1001")])
    make("other", room(speech(600), .5, 15), [], 600, "25")
    c = subprocess.run(tool+["scan",f"{R}/ref.mp4",f"{D}/other.mp4","-o",f"{D}/e3.json"]).returncode
    check(c == 1, "unrelated recording rejected")


def part_event():
    # ---- "event": a whole event with no reference named --------------------------------------------
    # A 4-track recorder (two stereo files, one clock, the second pair of microphones 1 m further away),
    # one channel pair also saved as two mono files, a louder copy of the other pair, a camera whose
    # recording is split into three files (one of them with its sound saved beside it), a short clip,
    # a camera that starts late and runs on after the recorder stopped, a clip that only that camera
    # overlaps, two finished edits, a duplicate file and a clip with no sound.
    E = f"{D}/ev"; os.makedirs(f"{E}/a"); r0 = 100                 # the recorder starts at event time r0
    def wav(name, y): wavfile.write(f"{E}/{name}", S, (y*32767).astype(np.int16))
    seg = truth[r0*S:(r0 + 600)*S]; ch = [room(seg, rt, 18) for rt in (.4, .5, .45, .55)]
    lag = int(.003*S); ch[2:] = [np.concatenate([np.zeros(lag), c[:-lag]]) for c in ch[2:]]
    m = max(abs(c).max() for c in ch)/.4
    w12, w34 = np.stack(ch[:2], 1)/m, np.stack(ch[2:], 1)/m
    wav("rec_12.wav", w12); wav("rec_34.wav", w34); wav("rec_3.wav", w34[:, 0]); wav("rec_4.wav", w34[:, 1]); wav("rec_12-norm.wav", w12*1.8)
    wav("mix13.wav", ((w12[:, 0] + w34[:, 0])/2)[15*S:215*S])    # a mix of one track from each file, cut: derived, but no plain copy
    clip(f"{D}/camA.mp4", heard(160, 400, 60, .9, 8), 400, bx)
    subprocess.run(["ffmpeg","-v","error","-y","-i",f"{D}/camA.mp4","-c","copy","-f","segment","-segment_time","150",
        "-segment_format","mpegts","-reset_timestamps","0",f"{E}/a/part%d.ts"], check=True)
    subprocess.run(["ffmpeg","-v","error","-y","-i",f"{E}/a/part1.ts","-vn","-c:a","pcm_s16le",f"{E}/a/part10001.wav"], check=True)
    clip(f"{E}/b.mp4", heard(400, 20, -40, .7, 8), 20, bx); shutil.copy(f"{E}/b.mp4", f"{E}/b_copy.mp4")
    clip(f"{E}/d.mp4", heard(520, 420, 50, .8, 8), 420, bx)
    clip(f"{E}/c.mp4", heard(800, 80, -30, .6, 8), 80, bx)
    wavfile.write(f"{D}/cut.wav", S, (w34[150*S:350*S]*32767).astype(np.int16))
    subprocess.run(["ffmpeg","-v","error","-y","-f","lavfi","-i","color=gray:s=160x90:r=10:d=200","-i",f"{D}/cut.wav",
        "-c:v","libx264","-preset","ultrafast","-c:a","aac","-shortest",f"{E}/final.mp4"], check=True)
    clip(f"{E}/mixed.mp4", ((w12[:, 1] + w34[:, 1])/2)[300*S:500*S], 200)   # an edit whose sound is a mix of two tracks: no plain copy
    wavfile.write(f"{E}/empty.wav", S, np.zeros(0, np.int16))                # a sound file with a header and nothing after it
    subprocess.run(["ffmpeg","-v","error","-y","-i",f"{E}/d.mp4","-c:v","libx264","-preset","ultrafast","-s","80x46","-c:a","aac",
        *bx,"-metadata","encoding_tool=Recoder 1.0",f"{E}/d-small.mp4"], check=True)     # a camera clip encoded again by some program
    open(f"{E}/talk.kdenlive", "w").write("<mlt/>\n"); clip(f"{E}/talk-E.mp4", speech(40), 40)
    subprocess.run(["ffmpeg","-v","error","-y","-f","lavfi","-i","color=gray:s=160x90:r=10:d=5","-c:v","libx264",
        "-preset","ultrafast",*bx,f"{E}/novoice.mp4"], check=True)

    os.makedirs(f"{E}/k3d"); wav("k3d/own_mix.wav", w12)                    # this project's own results: not looked at
    run = subprocess.run(tool+["event", E, "-o", f"{D}/ev.json", "--cache", f"{D}/cache"], capture_output=True, text=True)
    print(run.stdout, run.stderr)
    j = json.load(open(f"{D}/ev.json")); b = os.path.basename
    cam = {b(c["file"]): c for c in j["cameras"]}; rec = {b(f): r for r in j["recordings"] for f in r["files"]}
    out = {b(l["file"]): l for l in j["left_out"]}; same = {b(s["files"][1]): s for s in j["same_clock"]}
    check("own_mix" not in json.dumps(j), "event: a folder named k3d (this project's own results) is left alone")
    ref = b(j["reference"]); dref = .003 if ref == "rec_34.wav" else 0.   # event time 0 = the recorder's start
    def err(name, ppm, start, t0=0., t1=None):     # worst distance from the truth over the file, ms
        c = cam[name]; s = c.get("in_recording") or {"rate": 9, "offset": 9}
        return max(abs(s["rate"]*(t + t0) + s["offset"] - ((1 + ppm*1e-6)*t + start - r0 + dref)) for t in (0, t1 or c["duration"]))*1e3
    # 2. the reference
    check(ref in ("rec_12.wav", "rec_34.wav") and "sound-only" in j["reference_choice"]["why"],
          f"reference chosen without being named: {ref} ({j['reference_choice']['why']})")
    # placed directly: the split recording (one clock for its three files), the short clip, the late camera
    v0 = cam["part0.ts"]["video_start"]; ea = err("part0.ts", 60, 160, v0, 400); ra = rec["part0.ts"]
    check(len(ra["files"]) == 3 and ea < 5 and abs(ra["drift_ppm"] - 60) < 8 and not ra["indirect"],
          f"split recording placed as one clock: drift {ra.get('drift_ppm')} ppm (true +60), worst error {ea:.2f} ms")
    eb, ed = err("b.mp4", -40, 400), err("d.mp4", 50, 520)
    check(eb < 5 and not rec["b.mp4"]["indirect"], f"20 s clip placed: worst error {eb:.2f} ms")
    check(ed < 8 and not rec["d.mp4"]["indirect"], f"camera that overlaps the reference for 180 s only: worst error {ed:.2f} ms")
    # 3. no overlap with the reference: placed through the late camera, and marked
    ec = err("c.mp4", -30, 800); rc = rec["c.mp4"]
    check(rc["ok"] and rc["indirect"] and b(rc["via"] or "") == "d.mp4" and ec < 15,
          f"clip outside the reference placed through {b(rc.get('via') or '?')}, marked indirect: worst error {ec:.2f} ms")
    # 4. one clock: the recorder's two files, and a clip with its sidecar sound file
    o = "rec_34.wav" if ref == "rec_12.wav" else "rec_12.wav"; so = same.get(o, {})
    check(so.get("kind") == "one recorder" and cam[o]["sync"]["rate"] == 1 and cam[o]["sync"]["offset"] == 0
          and abs(abs(so.get("sound_delay_ms", 0)) - 3) < .5,
          f"two files of one recorder share its clock exactly; sound delay between them {so.get('sound_delay_ms')} ms (true 3)")
    sc = same.get("part10001.wav", {}); p1 = cam["part1.ts"]; side = cam["part10001.wav"]["sync"]
    gap = abs(side["offset"] - (p1["in_recording"]["rate"]*p1["audio_start"] + p1["in_recording"]["offset"]))*1e3 if side["ok"] else 1e9
    check(sc.get("kind") == "sidecar" and b(sc.get("of", "")) == "part1.ts" and side.get("rate") == p1["in_recording"]["rate"] and gap < 1,
          f"sidecar sound file tied to its clip: {gap:.3f} ms from the clip's first sound")
    # 5. derived files left out, each with its reason
    why = lambda n: out.get(n, {}).get("why", "")
    check("channel 1" in why("rec_3.wav") and "channel 2" in why("rec_4.wav") and b(out["rec_3.wav"]["of"]) == "rec_34.wav",
          "mono splits left out: " + why("rec_3.wav"))
    check("processed copy" in why("rec_12-norm.wav") and "5.1 dB louder" in why("rec_12-norm.wav") and b(out["rec_12-norm.wav"]["of"]) == "rec_12.wav",
          "normalised copy left out: " + why("rec_12-norm.wav"))
    check("finished edit" in why("final.mp4") and "copy of another recording" in why("final.mp4") and b(out["final.mp4"].get("of", "")) == "rec_34.wav",
          "finished edit left out by its sound: " + why("final.mp4"))
    check("named after the project" in why("talk-E.mp4"), "finished edit left out by its name: " + why("talk-E.mp4"))
    check("same file" in why("b_copy.mp4"), "duplicate left out: " + why("b_copy.mp4"))
    check("made from another recording" in why("mix13.wav") or "copy of part" in why("mix13.wav"), "mix of two tracks, cut, left out: " + why("mix13.wav"))
    check("finished edit" in why("mixed.mp4") and b(out.get("mixed.mp4", {}).get("of", "")) in ("rec_12.wav", "rec_34.wav"),
          "finished edit with a mix of two tracks for its sound left out: " + why("mixed.mp4"))
    ds = out.get("d-small.mp4", {}); dp = ds.get("in_recording", {"clip_offset": 9e9})
    gap = abs(dp["clip_offset"] - cam["d.mp4"]["in_recording"]["clip_offset"])*1e3
    check("a copy made by an encoding program (Recoder 1.0)" in why("d-small.mp4") and b(ds.get("of", "")) == "d.mp4" and gap < 2,
          f"a clip encoded again is left out as a copy, and keeps its place: {gap:.2f} ms from the clip it was made from")
    names = set(cam) | set(out)
    check(len(out) == 9 and not (set(cam) & set(out)) and len(names) == 20, f"{len(cam)} files kept, {len(out)} left out, none lost")
    nothing = ("novoice.mp4", "empty.wav"); why_not = lambda n: cam[n]["sync"].get("reason", "")
    check(run.returncode == 1 and not cam["novoice.mp4"]["sync"]["ok"] and "no sound" in why_not("novoice.mp4")
          and not cam["empty.wav"]["sync"]["ok"] and "empty" in why_not("empty.wav")
          and all(c["sync"]["ok"] for n, c in cam.items() if n not in nothing),
          f"clip without sound and sound file with nothing in it ({why_not('empty.wav')}) reported as not placed, everything else placed")
    # 6. loops
    L = j["loops"]
    check(L["checked"] >= 1 and L["worst_ms"] is not None and L["worst_ms"] < 5 and L["worst"]["ms"] == L["worst_ms"],
          f"loops: {L['checked']} checked, worst disagreement {L['worst_ms']} ms")
    evsync._N = [{"files": [{"file": f"/x/{k}"}], "x": np.zeros(8), "env": np.zeros(40000), "dur": 400.} for k in "rab"]      # made-up numbers: a loop that is 50 ms out
    P = evsync.Pairs(1); k = frozenset((1, 2)); tt = np.arange(0., 400., 8.)
    P.R[k] = {"ok": True, "L": 1, "S": 2, "good": 35, "of": 40, "score": .5, "overlap": 400., "d": 10., "slope": 0.}; P.F[k] = ((tt, np.full(len(tt), 10.05)), 300)
    pl = {u: {"rate": 1., "offset": o, "via": None} for u, o in ((0, 0.), (1, 5.), (2, 15.))}
    lp = evsync.loop_checks([0, 1, 2], 0, pl, P)
    check(len(lp) == 1 and abs(lp[0]["ms"] - 50) < .01, f"a loop that does not close is reported: {lp[0]['ms']} ms (true 50)")
    # 7. the known limit is stated
    check(abs(j["limits"]["sound_ms_per_10_m"] - 29.2) < .1 and "known limit" in run.stdout and "29 ms for 10 m" in run.stdout,
          "speed of sound stated as the known limit: " + str(j["limits"]["sound_ms_per_10_m"]) + " ms per 10 m")
    # 1. a rerun reads the cache, not the sources: it works with no ffmpeg to be found
    run2 = subprocess.run(tool+["event", E, "-o", f"{D}/ev2.json", "--cache", f"{D}/cache"], capture_output=True, text=True,
                          env={**os.environ, "PATH": "/nonexistent"})
    j2 = json.load(open(f"{D}/ev2.json")) if os.path.exists(f"{D}/ev2.json") else {"cache": {}, "cameras": []}
    same2 = [c["sync"] for c in j2["cameras"]] == [c["sync"] for c in j["cameras"]]
    check(j["cache"]["decoded"] == 20 and j2["cache"].get("decoded") == 0 and j2["cache"].get("reused") == 20 and same2,
          f"rerun without ffmpeg: {j2['cache'].get('reused')} files from the cache, same result: {same2}")
    # --ref names the clock to count on (here the late camera's); the fits still go through the recorder
    subprocess.run(tool+["event", E, "-o", f"{D}/ev3.json", "--cache", f"{D}/cache", "--no-decode", "--ref", f"{E}/d.mp4"], capture_output=True)
    j3 = json.load(open(f"{D}/ev3.json")); cam3 = {b(c["file"]): c for c in j3["cameras"]}; s = cam3["b.mp4"]["in_recording"]
    e3 = max(abs(s["rate"]*t + s["offset"] - ((1 - 40e-6)*t + 400 - 520)/(1 + 50e-6)) for t in (0, 20))*1e3
    check(b(j3["reference"]) == "d.mp4" and cam3["d.mp4"]["sync"]["rate"] == 1 and cam3["d.mp4"]["sync"]["offset"] == 0
          and b(j3["reference_choice"].get("hub", "")) == ref and e3 < 5 and j3["cache"]["decoded"] == 0,
          f"--ref names the clock, the fits still go through {ref}: the 20 s clip is {e3:.2f} ms from the truth on that clock")
    # a clip too short to show its own drift says so, and says whose rate it runs at
    rb, rd = rec["b.mp4"], rec["d.mp4"]
    check(rb.get("drift_measured") is False and b(rb.get("rate_from", "")) == ref and rb["rate"] == 1
          and rc.get("drift_measured") is False and b(rc.get("rate_from", "")) == "d.mp4" and rc["rate"] == rd["rate"]
          and ra.get("drift_measured") is True and "rate_from" not in ra and "drift not measured" in run.stdout,
          f"short clips run at the rate of what they were fitted to, and say so: {b(rb.get('rate_from', '?'))}, {b(rc.get('rate_from', '?'))}")

def part_odd():
    # scan: a file with too little sound, or none, is reported and the run goes on; a 7 s clip is placed
    subprocess.run(["ffmpeg","-v","error","-y","-f","lavfi","-i","color=gray:s=160x90:r=10:d=5","-c:v","libx264",
        "-preset","ultrafast",*bx,f"{D}/novoice.mp4"], check=True)
    clip(f"{D}/s2.mp4", heard(300, 2, 0, .6, 8), 2); clip(f"{D}/s7.mp4", heard(700, 7, 0, .6, 8), 7)
    rs = subprocess.run(tool+["scan", f"{R}/ref.mp4", f"{D}/s2.mp4", f"{D}/novoice.mp4", f"{D}/s7.mp4", "-o", f"{D}/e5.json"],
                        capture_output=True, text=True)
    j5 = json.load(open(f"{D}/e5.json")) if os.path.exists(f"{D}/e5.json") else {"cameras": [{}]*4}
    s2, sn, s7 = (c.get("sync", {"ok": None}) for c in j5["cameras"][1:4])
    e7 = max(abs(s7["rate"]*t + s7["offset"] - (t + 700)) for t in (0, 7))*1e3 if s7.get("ok") else 1e9
    check(rs.returncode == 1 and s2["ok"] is False and "too short" in s2.get("reason", "") and sn["ok"] is False and e7 < 5,
          f"scan goes on past a 2 s file ({s2.get('reason')}) and a file with no sound; a 7 s clip is placed {e7:.2f} ms from the truth")
    if rs.returncode not in (0, 1) or e7 > 5: print(rs.stdout, rs.stderr)
    # a balanced feed on a stereo input: one signal on both channels, upside down on one of them.
    # Alone, a plain sum leaves only noise, so that channel is turned over. Beside sound the channels share
    # the right way up (the camera's own microphones), the plain sum is used: it cancels the feed.
    y = heard(250, 150, 30, .7, 10); y = y/abs(y).max()*.3; nz = lambda: rng.standard_normal(len(y))*y.std()*.2
    def stereo(name, l, r): wavfile.write(f"{D}/{name}", S, (np.clip(np.stack([l, r], 1), -1, 1)*32767).astype(np.int16))
    fd = speech(150); fd = fd/abs(fd).max()*.6                    # a louder feed that nothing else recorded
    stereo("inv.wav", y + nz(), -y + nz()); stereo("both.wav", y + fd, y - fd); stereo("plain.wav", y + nz(), .9*y + nz())
    os.makedirs(f"{D}/cache")
    ai, ab, ap = (evsync.analyse(f"{D}/{n}.wav", f"{D}/cache") for n in ("inv", "both", "plain"))
    def placed(name):
        r = subprocess.run(tool+["scan", f"{R}/ref.mp4", f"{D}/{name}", "-o", f"{D}/e6.json"], capture_output=True, text=True)
        s = json.load(open(f"{D}/e6.json"))["cameras"][1]["sync"] if r.returncode == 0 else {"ok": False}
        return max(abs(s["rate"]*t + s["offset"] - ((1 + 30e-6)*t + 250)) for t in (0, 150))*1e3 if s["ok"] else 1e9
    ei, eb = placed("inv.wav"), placed("both.wav")
    check((ai["mix"] or {}).get("used") == "turned over" and (ab["mix"] or {}).get("used") == "plain sum" and ap["mix"] is None and ei < 5 and eb < 5,
          f"a signal upside down on one channel: alone, the channel is turned over ({ei:.2f} ms from the truth); "
          f"beside sound the channels share, the plain sum is used ({eb:.2f} ms)")
    # a sound track that is empty but for a few seconds (a screen recording's own sound) is not used to place anything
    z = np.zeros(600*8000, np.int16); z[100*8000:120*8000] = (rng.standard_normal(20*8000)*3000).astype(np.int16)
    info = lambda m: {"file": "/x/s.mp4", "mono": m, "audio_start": 0., "start": 0., "video": {"codec_name": "h264"}}
    ns, nf = evsync.make_node([info(z)]), evsync.make_node([info((rng.standard_normal(600*8000)*3000).astype(np.int16))])
    check(ns["sparse"] and ns["active"] == 20 and not ns["quiet"] and not nf["sparse"],
          f"sound track empty but for {ns['active']} s of 10 min is set aside; a full one is not")
    # a decode that stops early must not pass for the whole file: a stand-in ffmpeg cuts the first read to 5 s
    real = shutil.which("ffmpeg"); os.mkdir(f"{D}/shim")
    open(f"{D}/shim/ffmpeg", "w").write(f'#!/bin/sh\nif [ ! -e "{D}/shim/cut" ]; then touch "{D}/shim/cut"; exec "{real}" -t 5 "$@"; fi\nexec "{real}" "$@"\n')
    os.chmod(f"{D}/shim/ffmpeg", 0o755); path0 = os.environ["PATH"]; os.environ["PATH"] = f"{D}/shim:{path0}"
    got = len(evsync.decode(f"{D}/plain.wav", 2, 150.0))/8000; os.environ["PATH"] = path0
    check(os.path.exists(f"{D}/shim/cut") and abs(got - 150) < .1, f"decode that stopped after 5 s was read again: {got:.1f} s of 150 s")

def slides(path, y, start, ppm, dur, fps, at, box, seed=0, shows=True):
    """A camera's file: sound y, and a picture in which a display (box) changes its brightness at event times `at`."""
    w, h = 96, 54; f = evsync.np.float64(eval(fps)); n = int(dur*f); r = np.random.default_rng(seed)
    wavfile.write(f"{path}.tmp.wav", S, (y/abs(y).max()*.8*32767).astype(np.int16))
    p = subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","gray","-s",f"{w}x{h}","-r",fps,"-i","-","-i",f"{path}.tmp.wav",
        "-c:v","libx264","-preset","ultrafast","-crf","12","-g","15","-pix_fmt","yuv420p","-c:a","aac","-shortest",*bx,path], stdin=subprocess.PIPE)
    lv = np.random.default_rng(5).permutation(np.linspace(40, 220, len(at) + 1))      # the same slides for every camera
    x0, y0, x1, y1 = box
    for k in range(n):
        t = (1 + ppm*1e-6)*k/f + start
        g = np.full((h, w), 90.)
        if shows:
            g[y0:y1, x0:x1] = .8*lv[np.searchsorted(at, t, "right")]
        c = int(w/2 + 30*np.sin(t/3)); g[40:54, c:c + 8] = 25                           # somebody walks about in front
        p.stdin.write(np.clip(g + r.normal(0, 2, g.shape), 0, 255).astype(np.uint8).tobytes())
    p.stdin.close(); assert p.wait() == 0

def part_picture():
    # Two cameras film one display; sound reaches their microphones 10 and 45 ms after it is made. Set by sound alone,
    # their pictures are 35 ms apart. A third camera does not see the display.
    from concurrent.futures import ThreadPoolExecutor
    E = f"{D}/pic"; os.makedirs(E); r0 = 20; dl = {"near.mp4": .010, "far.mp4": .045, "blind.mp4": .020}
    at = np.sort(np.arange(36)*9. + 45 + np.random.default_rng(3).uniform(-2, 2, 36))     # event times of the slide changes
    wavfile.write(f"{E}/rec.wav", S, (lambda y: (y/abs(y).max()*.8*32767).astype(np.int16))(heard(r0, 380, 0, .3, 20)))
    cam = {"near.mp4": (30, 350, 20, "30000/1001", (10, 5, 50, 35), True), "far.mp4": (25, 360, -15, "25", (40, 8, 80, 30), True),
           "blind.mp4": (40, 300, 5, "30000/1001", (0, 0, 1, 1), False)}
    snd = {n: heard(c[0] - dl[n], c[1], c[2], .5, 14) for n, c in cam.items()}
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda n: slides(f"{E}/{n}", snd[n], cam[n][0], cam[n][2], cam[n][1], cam[n][3], at, cam[n][4], len(n), cam[n][5]), cam))
    for n in cam: os.remove(f"{E}/{n}.tmp.wav")
    ev = f"{D}/pic.json"
    subprocess.run(tool+["event", E, "-o", ev, "--cache", f"{D}/cache"], capture_output=True)
    r = subprocess.run(tool+["picture", ev], capture_output=True, text=True); print(r.stdout, r.stderr)
    def read():
        j = json.load(open(ev)); return j, {os.path.basename(c["file"]): c for c in j["cameras"]}
    def shown(c, n):        # worst distance, over the file, between when a picture was taken and when it is to be shown (ms; recorder clock)
        s, (start, dur, ppm) = c["in_recording"], cam[n][:3]
        return max(abs(s["rate"]*t + s["offset"] + c["picture"]["offset"] - ((1 + ppm*1e-6)*t + start - r0)) for t in (0, dur))*1e3
    j, c = read(); near, far, blind = (c[n]["picture"] for n in ("near.mp4", "far.mp4", "blind.mp4"))
    d = (far["offset"] - near["offset"])*1e3 if near["measured"] and far["measured"] else 1e9
    check(r.returncode == 0 and abs(d - 35) < 7 and near["zero"] and near["offset"] == 0 and far["steps"] >= 20 and abs(d - 35) < 4*far["error_ms"] + 2,
          f"picture offset: the far camera's pictures are to be shown {d:+.1f} ms later than the near one's (true +35.0), "
          f"said to be good to {far.get('error_ms')} ms, from {far.get('steps')} slide changes")
    check(blind["measured"] is False and blind["offset"] is None and blind["reason"], f"camera that shows no step: not measured ({blind['reason']})")
    s0 = {n: dict(c[n]["in_recording"]) for n in cam}; eo = json.load(open(ev))
    # the near camera's own distance from the speaker, when known, completes every offset
    subprocess.run(tool+["picture", ev, "--again", "--distance", "near.mp4", "3.43"], capture_output=True)
    j, c = read(); e = [shown(c[n], n) for n in ("near.mp4", "far.mp4")]
    check(abs(c["near.mp4"]["picture"]["offset"] - .010) < 1e-4 and max(e) < 9 and {n: c[n]["in_recording"] for n in cam} == s0,
          f"with that camera's distance given, pictures of both are shown when they were taken: {e[0]:.1f} and {e[1]:.1f} ms off; the sound result is not touched")
    # a new "event" run over the same file keeps what was measured, worked out on the new placement
    subprocess.run(tool+["event", E, "-o", ev, "--cache", f"{D}/cache", "--ref", f"{E}/far.mp4"], capture_output=True)
    j, c = read(); d2 = (c["far.mp4"]["picture"]["offset"] - c["near.mp4"]["picture"]["offset"])*1e3
    check(os.path.basename(j["reference"]) == "far.mp4" and abs(d2 - d) < 1, f"a new event run keeps the measured steps: {d2:+.1f} ms on another reference")

def part_trust():
    # The same music is played twice. A clip of the first playing, made before the recorder was started, matches the
    # second one perfectly: a wrong place. The camera's own clock, or the lack of any other agreement, must expose it.
    E = f"{D}/tr"; os.makedirs(f"{E}/nodate"); r0 = 600
    src = truth.copy(); tune = speech(50); tune *= 1.5
    for t in (300, 1000): src[t*S:(t + 50)*S] = tune
    wavfile.write(f"{E}/rec.wav", S, (lambda y: (y/abs(y).max()*.8*32767).astype(np.int16))(heard(r0, 800, 0, .3, 20, src)))
    day = lambda t: ["-metadata", "creation_time=" + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(1.7e9 + t))]
    for n, start, dur in (("MVI_0001", 200, 230), ("MVI_0002", 640, 200), ("MVI_0003", 860, 130), ("MVI_0004", 1010, 200)):
        clip(f"{E}/{n}.mp4", heard(start, dur, 20, .6, 10, src), dur, bx + day(start))
    clip(f"{E}/whole.mp4", heard(620, 760, -30, .6, 10, src), 760, bx)
    def run(name, *files):
        r = subprocess.run(tool+["event", *files, "-o", f"{D}/{name}.json", "--cache", f"{D}/cache"], capture_output=True, text=True); print(r.stdout, r.stderr)
        j = json.load(open(f"{D}/{name}.json")); return j, {os.path.basename(c["file"]): c for c in j["cameras"]}
    off = lambda c, start, ppm: abs(c["in_recording"]["offset"] - (start - r0))*1e3 if c["sync"]["ok"] else 1e9
    j, c = run("trust", E); e = [off(c[f"MVI_000{k}.mp4"], s, 20) for k, s in ((2, 640), (3, 860), (4, 1010))]
    w = c["MVI_0001.mp4"]
    check(not w["sync"]["ok"] and max(e) < 8 and any("MVI_0001.mp4" in " ".join(s["files"]) for s in j["matches_set_aside"]),
          f"clip that matched the second playing of the same music is given no place; the others are {max(e):.1f} ms from the truth at worst")
    near = w.get("by_camera_clock", {}).get("start", 1e9)
    check(abs(near - (200 - r0)) < 1.5, f"its camera's own clock says about where it belongs: {near} s (true {200 - r0})")
    ok = [c[f"MVI_000{k}.mp4"]["sync"] for k in (2, 3, 4)]
    check(all(s["confidence"] == "confirmed" and s["camera_clock"] == "agrees" and s["good_to_ms"] < 10 for s in ok),
          f"the right ones are confirmed by others and by the camera's clock, good to {max(s['good_to_ms'] for s in ok)} ms")
    shutil.copy(f"{E}/whole.mp4", f"{E}/nodate/whole.mp4"); shutil.copy(f"{E}/rec.wav", f"{E}/nodate/rec.wav")     # the same without any date
    clip(f"{E}/nodate/early.mp4", heard(200, 230, 20, .6, 10, src), 230, bx)
    j, c = run("trust2", f"{E}/nodate"); w = c["early.mp4"]["sync"]
    check(not w["ok"] and c["whole.mp4"]["sync"]["ok"], f"the same with no date in the file: no place for it ({w.get('reason') if not w['ok'] else w})")
    # made-up numbers. A loop that is an hour out: the false match is the one that rests on the least sound
    def nodes(n): return [{"files": [{"file": f"/x/{k}"}], "x": np.zeros(8), "env": np.zeros(60000), "t0": 0., "dur": 600. if k else 6000., "audio_only": not k,
                           "name": str(k)} for k in range(n)]
    def match(P, a, b, d, good, of=40):     # recording b (shorter) lies d seconds into a
        k = frozenset((a, b)); tt = np.arange(0., 590., 8.)
        P.R[k] = {"ok": True, "L": a, "S": b, "good": good, "of": of, "score": .6, "overlap": 600., "d": d, "slope": 0., "spots": [], "pts": None}
        P.F[k] = ((tt, np.full(len(tt), d)), 300)
    evsync._N = nodes(3); P = evsync.Pairs(1); aside = []
    match(P, 0, 1, 1000., 40); match(P, 0, 2, 1100., 38); match(P, 1, 2, 3700., 12)
    g = evsync.settle([0, 1, 2], P, [(None, None)]*3, aside); pl = g[0][3]
    check(len(g) == 1 and max(abs(pl[u]["offset"] - pl[0]["offset"] - o) for u, o in ((1, 1000.), (2, 1100.))) < 1e-6 and len(aside) == 1 and sorted(aside[0]["files"]) == ["/x/1", "/x/2"],
          f"a loop that is an hour out: the false match is set aside, the places stay ({aside[0]['why'] if aside else 'nothing set aside'})")
    P = evsync.Pairs(1); aside = []           # now the false match is the one that gave a recording its place
    match(P, 0, 1, 4600., 9); match(P, 0, 2, 1100., 38); match(P, 1, 2, 100., 37)
    g = evsync.settle([0, 1, 2], P, [(None, None)]*3, aside); pl = g[0][3]
    d = pl[1]["offset"] - pl[0]["offset"]
    check(len(g) == 1 and abs(d - 1000) < 1e-6 and len(aside) == 1 and sorted(aside[0]["files"]) == ["/x/0", "/x/1"],
          f"the false match had given a recording its place: it is placed again through another ({d} s, true 1000)")

    # two cameras each match the recorder in the same place, and both clocks are off by the same 900 s there: it was paused
    evsync._N = nodes(7); P = evsync.Pairs(1); aside = []
    for k, d in ((1, 0.), (2, 20.), (3, 700.), (4, 720.), (5, 1400.), (6, 1420.)): match(P, 0, k, d, 6 if k < 3 else 36)
    clock = [(None, None)] + [(5000. + d - (900 if d < 600 else 0), 1 + (k % 2)) for k, d in ((1, 0.), (2, 20.), (3, 700.), (4, 720.), (5, 1400.), (6, 1420.))]
    g = evsync.settle(list(range(7)), P, clock, aside); pl = g[0][3]
    check(not aside and len(pl) == 7 and pl[1].get("clock_off_s") == -900, "recorder that was paused: two cameras say the same, so their places stay, with a note")
    # morning and afternoon, tied by one weak match between a morning and an afternoon file; one camera ran in both
    P = evsync.Pairs(1); aside = []
    for k, d in ((1, 0.), (2, 700.), (3, 1400.)): match(P, 0, k, d, 36)
    match(P, 4, 5, 0., 36); match(P, 4, 6, 200., 36); match(P, 3, 6, 50., 6)
    clock = [(None, None), (5000., 1), (5700., 1), (6400., None), (None, None), (17000., 1), (17200., 1)]
    clock[3] = (None, None)
    g = evsync.settle(list(range(7)), P, clock, aside)
    check(sorted(map(len, (x[0] for x in g))) == [3, 4] and len(aside) == 1 and sorted(aside[0]["files"]) == ["/x/3", "/x/6"],
          f"two halves of a day tied by one weak match: taken apart again ({aside[0]['why'] if aside else 'nothing set aside'})")

PARTS = {"event": part_event, "late": part_late, "early": part_early, "picture": part_picture, "trust": part_trust, "odd": part_odd}
T = 1500
if len(sys.argv) > 1:
    R = sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp()
    D = f"{R}/{sys.argv[1]}"; os.makedirs(D, exist_ok=True); truth = speech(T)
    if not os.path.exists(f"{R}/ref.mp4") and sys.argv[1] in ("late", "early", "odd"):
        D, d = R, D; make("ref", room(truth[:refdur*S], .5, 15), ev, refdur, "30000/1001"); D = d
    PARTS[sys.argv[1]]()
    sys.exit(bad)
R = D = tempfile.mkdtemp(); truth = speech(T)
t0 = time.time()
logs = {p: open(f"{R}/{p}.log", "w") for p in PARTS}
env = {**os.environ, "PYTHONUNBUFFERED": "1"}
kids = {p: subprocess.Popen([sys.executable, os.path.abspath(__file__), p, R], stdout=logs[p], stderr=subprocess.STDOUT, env=env) for p in ("event", "picture", "trust")}
make("ref", room(truth[:refdur*S], .5, 15), ev, refdur, "30000/1001")      # the parts below share this one
kids.update({p: subprocess.Popen([sys.executable, os.path.abspath(__file__), p, R], stdout=logs[p], stderr=subprocess.STDOUT, env=env) for p in ("late", "early", "odd")})
done = {}
while len(done) < len(kids):
    time.sleep(.2)
    for p, k in kids.items():
        if p not in done and k.poll() is not None:
            done[p] = k.returncode
            print(f"==== {p}: exit {k.returncode}, {time.time() - t0:.0f} s after the start\n" + open(f"{R}/{p}.log").read(), flush=True)
text = "".join(open(f"{R}/{p}.log").read() for p in PARTS).split("\n")
n, f = (sum(l.startswith(w) for l in text) for w in ("PASS", "FAIL"))
print(f"{n} checks passed, {f} failed; parts that did not finish well: {', '.join(p for p, rc in done.items() if rc) or 'none'}; {time.time() - t0:.0f} s")
shutil.rmtree(R, ignore_errors=True)
sys.exit(1 if f or any(done.values()) else 0)
