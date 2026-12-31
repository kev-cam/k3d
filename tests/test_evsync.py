"""Synthetic two-camera talk with known offset/drift; white flashes check the video path."""
import json, os, subprocess, sys, tempfile
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
from scipy.io import wavfile
S = 16000; rng = np.random.default_rng(1); here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tool = [sys.executable, os.path.join(here, "evsync.py")]
D = tempfile.mkdtemp()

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

T = 1500; truth = speech(T); ev = np.array([200., 600., 1000., 1150.])
refdur = 1200
make("ref", room(truth[:refdur*S], .5, 15), ev, refdur, "30000/1001")
bad = 0
for name, start, ppm, snr, fps in [("late", 137.437, 85, 5, "25"), ("early", -60.21, -120, 0, "30000/1001")]:
    # camera sees event time t_ref = rate*t_cam + start
    rate = 1 + ppm*1e-6; dur = 1000
    src = truth if start >= 0 else np.concatenate([speech(100), truth])
    pad = 0 if start >= 0 else 100
    tc = np.arange(dur*S)/S
    y = np.interp((rate*tc + start + pad)*S, np.arange(len(src)), src)
    fl = [(e-start)/rate for e in ev if 0 < (e-start)/rate < dur-1]
    make(name, room(y, .9, snr), fl, dur, fps)
    subprocess.run(tool+["scan",f"{D}/ref.mp4",f"{D}/{name}.mp4","-o",f"{D}/e.json"], check=True)
    s = json.load(open(f"{D}/e.json"))["cameras"][1]["sync"]
    err = max(abs(s["rate"]*t+s["offset"]-(rate*t+start)) for t in (0, dur))*1e3
    subprocess.run(tool+["align",f"{D}/{name}.mp4",f"{D}/ref.mp4",f"{D}/{name}_al.mkv"], check=True)
    a, r = flash_times(f"{D}/{name}_al.mkv", 30000/1001), flash_times(f"{D}/ref.mp4", 30000/1001)
    fe = max(min(abs(r-t)) for t in a)*1e3 if len(a) == len(fl) else 1e9
    subprocess.run(tool+["scan",f"{D}/ref.mp4",f"{D}/{name}_al.mkv","-o",f"{D}/e2.json"], check=True)
    s2 = json.load(open(f"{D}/e2.json"))["cameras"][1]["sync"]
    ok = err < 5 and fe < 50 and abs(s2["offset"]) < .005 and abs(s2["drift_ppm"]) < 5
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}: worst timing error {err:.2f} ms, flashes {len(a)}/{len(fl)} worst {fe:.1f} ms\n")
make("other", room(speech(600), .5, 15), [], 600, "25")
c = subprocess.run(tool+["scan",f"{D}/ref.mp4",f"{D}/other.mp4","-o",f"{D}/e3.json"]).returncode
print("PASS" if c == 1 else "FAIL", "unrelated recording rejected"); bad += c != 1
sys.exit(bad)
