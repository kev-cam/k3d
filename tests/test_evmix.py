#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test evmix.py on made-up recordings. No real footage. Takes two to three minutes.

A speech-like source (noise shaped like speech, switched on and off in phrases and syllables,
plus tones) is heard by four microphones on three recorders, each with its own delay, gain,
noise, hum and clock. Everything is made from a 192 kHz master by interpolation, so a delay,
a moving source and a drifting clock are all the same operation.

Event 1 (still speaker): the timeline's clock rates are a little wrong, one microphone clips
in a loud passage, and someone in the audience talks for six seconds.
Event 2 (speaker walks to and fro): the delays must follow.
Event 3 (questions from the seats, nothing stands near them): no microphone gains more than about 2 dB and no two
recorders hear the questions 5 ms earlier; only the direction at the recorder's own microphones differs, by
0.1 to 0.2 ms. The speaker also spends 70 s at a second spot, which must not pass for the audience.

Stated margins:
  stems line up with the made-up delays within 0.1 ms at the start, middle and end;
  the mix's signal-to-noise is at least 3 dB better than the best single microphone's;
  in the clipped passage the mix is at least 6 dB better than the clipped microphone;
  the delay track follows the moving source within 0.1 ms (rms).
"""
import json, os, subprocess, sys, tempfile, time, wave
import numpy as np
from scipy import signal
from scipy.linalg import solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import evmix

MR = 192000
SR = 48000
FAILS = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def phrases(dur, rng, force_on=(), force_off=()):
    """On/off envelope at MR: phrases of 1.5-4 s, pauses of 0.5-1.2 s, syllables inside."""
    n = int(dur * MR)
    t = np.arange(n) / MR
    on = np.zeros(n)
    p = 0.4
    while p < dur - 0.5:
        L = rng.uniform(1.5, 4.0)
        a, b = int(p * MR), int(min(p + L, dur - 0.3) * MR)
        on[a:b] = 0.55 + 0.45 * np.sin(2 * np.pi * rng.uniform(3, 6) * t[a:b] + rng.uniform(0, 6))
        p += L + rng.uniform(0.5, 1.2)
    for a, b in force_on:
        on[int(a * MR):int(b * MR)] = 0.55 + 0.45 * np.sin(2 * np.pi * 4.3 * t[int(a * MR):int(b * MR)])
    for a, b in force_off:
        on[int(a * MR):int(b * MR)] = 0
    k = int(0.02 * MR)
    return np.convolve(on, np.hanning(k) / np.hanning(k).sum(), "same")


def voice(dur, seed, tones, band, **kw):
    rng = np.random.default_rng(seed)
    n = int(dur * MR)
    x = signal.sosfilt(signal.butter(2, band, "bandpass", fs=MR, output="sos"), rng.standard_normal(n))
    x /= x.std()
    t = np.arange(n) / MR
    for f in tones:
        x += 0.5 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6))
    env = phrases(dur, rng, **kw)
    x *= env
    return 0.1 * x / np.sqrt((x ** 2).mean() / max((env > 0.3).mean(), 1e-3)), env


def noise(n, sr, rng):
    x = signal.sosfilt(signal.butter(2, [100, 6000], "bandpass", fs=sr, output="sos"), rng.standard_normal(n))
    return x / x.std()


def hear(src, te, delay, gain):
    """The source as heard at event times te (s), delayed by delay (s, may vary)."""
    return gain * np.interp((te - delay) * MR, np.arange(len(src)), src, left=0, right=0)


def write_wav(path, chans, sr):
    x = np.clip(np.round(np.stack(chans, 1) * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[1]); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(x.tobytes())


def entry(path, dur, rate=1.0, offset=0.0, index=None):
    e = {"file": path, "duration": dur, "start": None, "video": None, "video_start": None, "audio_start": None,
         "sync": {"ok": True, "offset": offset, "rate": rate, "clip_offset": offset, "residual_ms": 1.0}}
    if index is not None:
        e["in_recording"] = {"index": index, "rate": rate, "offset": offset, "clip_offset": offset}
    return e


def build(folder, dur, mics, devices, sources, rate_err, quiet_from=None):
    """mics: [(device, delay fn, gain, snr dB, hum?, [(source index, delay fn, gain)])], devices: [(sr, rate, offset)].
    quiet_from: event time at which the room's background drops by 15 dB (a fan is switched off)."""
    rng = np.random.default_rng(7)
    files = []
    speech_rms = 0.1
    for k, (sr, rate, off) in enumerate(devices):
        n = int((dur - max(off, 0) - 0.5 + (2.0 if off < 0 else 0)) / rate * sr) if k else int(dur * sr)
        tc = np.arange(n) / sr
        te = rate * tc + off
        chans = []
        for dev, dly, gain, snr, hum, extra in mics:
            if dev != k:
                continue
            x = hear(sources[0], te, dly(te), gain)
            for si, d2, g2 in extra:
                x += hear(sources[si], te, d2(te), g2)
            room = gain * speech_rms * 10 ** (-snr / 20) * noise(n, sr, rng)
            x += room if quiet_from is None else room * np.where(te > quiet_from, 10 ** (-15 / 20), 1.0)
            if hum:
                for h, amp in ((1, 1.0), (2, 0.6), (3, 0.5), (5, 0.3)):
                    x += gain * speech_rms * 10 ** (-22 / 20) * amp * np.sin(2 * np.pi * 60.0 * h * tc + h)
            chans.append(x)
        path = os.path.join(folder, f"dev{k}.wav")
        write_wav(path, chans, sr)
        if k == 0:
            files.append(entry(path, n / sr))
        else:                           # the timeline's rate is off; its line crosses the truth mid-event
            r2 = rate + rate_err[k]
            tcm = (dur / 2 - off) / rate
            files.append(entry(path, n / sr, r2, dur / 2 - r2 * tcm, index=k - 1))
    tl = os.path.join(folder, "event.json")
    with open(tl, "w") as f:
        json.dump({"version": 2, "reference": files[0]["file"], "cameras": files}, f)
    return tl


def run(tl, out, *opts):
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "evmix.py"), tl, "-o", out, "--plain", *opts],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
    check(f"evmix runs ({time.time() - t:.0f} s)", r.returncode == 0)
    return r.returncode == 0


def read_wav(path):
    with open(path, "rb") as f:
        head = f.read(80)
        kind = struct_kind(head)
        data = f.read()
    if kind == 3:
        return np.frombuffer(data, "<f4").astype(np.float64)
    b = np.frombuffer(data[:len(data) // 3 * 3], np.uint8).reshape(-1, 3)
    v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int8).astype(np.int32) << 16))
    return v / 8388608.0


def struct_kind(head):
    return int.from_bytes(head[56:58], "little")        # format tag: 3 float, 1 PCM


def delay_of(y, s, lo, hi, guess):
    """Delay (s) of y against the clean source s over samples lo..hi, to a few microseconds."""
    n = 1 << int(np.ceil(np.log2(hi - lo)))
    C = np.fft.rfft(y[lo:hi], n) * np.conj(np.fft.rfft(s[lo:hi], n))
    r = np.fft.irfft(C, n * 8)
    g = int(guess * SR * 8)
    w = 8 * 96                                            # search 2 ms either side of the made-up delay
    k = g - w + int(np.argmax(r[g - w:g + w]))
    den = r[k - 1] - 2 * r[k] + r[k + 1]
    return (k + 0.5 * (r[k - 1] - r[k + 1]) / den) / (SR * 8)


def snr_db(y, s, mask, d0, taps=9):
    """How much of y is the clean source s (any gain, small delay around d0 samples) against the rest, in dB."""
    idx = np.flatnonzero(mask)
    cols = [np.roll(s, d0 + k - taps // 2)[idx] for k in range(taps)]
    ym = y[idx]
    A = np.array([[np.dot(a, b) for b in cols] for a in cols])
    p = np.array([np.dot(a, ym) for a in cols])
    h = solve(A + 1e-9 * np.trace(A) / taps * np.eye(taps), p)
    fit = sum(hk * c for hk, c in zip(h, cols))
    return 10 * np.log10((fit ** 2).sum() / ((ym - fit) ** 2).sum())


def on_event_grid(stem, first, n):
    y = np.zeros(n)
    k = min(len(stem), n - first)
    y[first:first + k] = stem[:k]
    return y


def event1(folder):
    dur = 64.0
    clip, aud, aud2 = (20.0, 22.5), (40.0, 46.0), (52.0, 57.0)
    speaker, env = voice(dur, 1, (227, 461, 683), [150, 5000], force_on=[(19.5, 23.0)],
                         force_off=[(39.5, 46.5), (51.5, 57.5)])
    speaker[int(clip[0] * MR):int(clip[1] * MR)] *= 5.0                     # a loud passage
    person, _ = voice(dur, 2, (311, 577), [200, 4000], force_on=[aud], force_off=[(0, aud[0]), (aud[1], dur)])
    # a second person, far from every microphone: none hears them much louder, only earlier
    far, _ = voice(dur, 4, (277, 523), [200, 4000], force_on=[aud2], force_off=[(0, aud2[0]), (aud2[1], dur)])
    const = lambda v: (lambda te: v)
    D = [0.0030, 0.0034, 0.0090, 0.0140]
    mics = [(0, const(D[0]), 1.0, 14, True, [(1, const(0.0160), 0.12), (2, const(0.0200), 0.30)]),   # the only one that clips
            (0, const(D[1]), 0.2, 13, True, [(1, const(0.0164), 0.026), (2, const(0.0204), 0.06)]),
            (1, const(D[2]), 0.15, 11, False, [(1, const(0.0060), 0.15), (2, const(0.0080), 0.066)]),
            (2, const(D[3]), 0.12, 9, True, [(1, const(0.0020), 0.3), (2, const(0.0060), 0.053)])]  # the first person is nearest to this one
    devices = [(44100, 1.0, 0.0), (48000, 1 + 60e-6, -2.5), (48000, 1 - 35e-6, 1.7)]
    tl = build(folder, dur, mics, devices, [speaker, person, far], {1: 6e-6, 2: -4e-6})
    out = os.path.join(folder, "out1")
    if not run(tl, out, "--trim-min", "30"):
        return
    st = json.load(open(os.path.join(out, "stems.json")))
    rep = json.load(open(os.path.join(out, "report.json")))
    seg = json.load(open(os.path.join(out, "segments.json")))
    n = st["samples"]
    s48 = signal.resample_poly(speaker, 1, 4)[:n]
    check("four stems", len(st["stems"]) == 4, f"{len(st['stems'])}")

    # 1. stems line up after drift correction
    worst, stems = 0.0, []
    for m, d in zip(st["stems"], D):
        y = on_event_grid(read_wav(os.path.join(out, m["file"])), m["first_sample"], n)
        stems.append(y)
        for c in (8.0, 31.0, 57.0):
            lo, hi = int((c - 4) * SR), int((c + 4) * SR)
            worst = max(worst, abs(delay_of(y, s48, lo, hi, d) - d))
    check("stems line up within 0.1 ms after drift correction", worst < 1e-4, f"worst {worst * 1e3:.3f} ms")
    check("leftover clock drift was found", len(st["trims"]) == 2 and
          all(abs(t["ppm"] - w) < 1.5 for t, w in zip(sorted(st["trims"], key=lambda t: t["clock"]), (6.0, -4.0))),
          ", ".join(f"{t['ppm']:+.2f} ppm" for t in st["trims"]))

    # 2. signal-to-noise: speaker only, outside the clipped passage and the audience stretch
    t = np.arange(n) / SR
    mask = ((t > 1) & (t < dur - 1) & ~((t > clip[0] - 0.5) & (t < clip[1] + 0.5)) & ~((t > aud[0] - 1) & (t < aud[1] + 1))
            & ~((t > aud2[0] - 1) & (t < aud2[1] + 1)))
    single = [snr_db(y, s48, mask, int(d * SR)) for y, d in zip(stems, D)]
    mix = read_wav(os.path.join(out, "mix.wav"))[:n]
    plain = read_wav(os.path.join(out, "mix_plain.wav"))[:n]
    ref = [m["id"] for m in st["stems"]].index(st["reference"])
    s_mix, s_plain = snr_db(mix, s48, mask, int(D[ref] * SR)), snr_db(plain, s48, mask, int(D[ref] * SR))
    check("mix beats the best single microphone by 3 dB", s_mix >= max(single) + 3.0,
          f"microphones {', '.join(f'{v:.1f}' for v in single)} dB; mix before the gate {s_plain:.1f} dB; mix {s_mix:.1f} dB")
    check("the mix before the gate already beats the best microphone", s_plain > max(single) + 1.0, f"{s_plain - max(single):+.1f} dB")

    # 3. the clipped passage
    pm = (t > clip[0] + 0.1) & (t < clip[1] - 0.1)
    c_single, c_mix = snr_db(stems[0], s48, pm, int(D[0] * SR)), snr_db(mix, s48, pm, int(D[ref] * SR))
    rp = [r for r in rep["repairs"] if r["what"] == "clipped" and r["start"] < clip[1] and r["end"] > clip[0]]
    check("the clipped passage is found and listed", bool(rp) and all(r["repaired"] for r in rp)
          and st["stems"][0]["clipped_samples"] > 100 and all(m["clipped_samples"] == 0 for m in st["stems"][1:]),
          f"{len(rp)} stretches, {st['stems'][0]['clipped_samples']} samples, all in the first microphone")
    check("no clipping found outside the passage", not [r for r in rep["repairs"] if r["start"] > clip[1] + 0.5 or r["end"] < clip[0] - 0.5],
          f"{len(rep['repairs'])} flagged stretches in all")
    check("the clipped passage is repaired (mix 6 dB better than the clipped microphone)", c_mix >= c_single + 6 and c_mix > 10,
          f"clipped microphone {c_single:.1f} dB, mix {c_mix:.1f} dB")

    # 4. hum, levels, segments
    a, b = rep["best_single_microphone"], rep["mix"]
    check("hum is found and removed", a["hum_db"] is not None and (b["hum_db"] is None or b["hum_db"] < a["hum_db"] - 15),
          f"{a['hum_db']} dB -> {b['hum_db']} dB")
    check("speech stands further over the pauses", b["speech_over_pauses_db"] > a["speech_over_pauses_db"] + 3,
          f"{a['speech_over_pauses_db']} dB -> {b['speech_over_pauses_db']} dB")
    cover = lambda who, lo, hi: sum(max(0.0, min(s["end"], hi) - max(s["start"], lo)) for s in seg["segments"] if s["who"] == who)
    check("the audience stretch is found", cover("audience", *aud) > 0.7 * (aud[1] - aud[0]), f"{cover('audience', *aud):.1f} of 6.0 s")
    check("a person far from every microphone is found by where the sound comes from",
          cover("audience", *aud2) > 0.6 * (aud2[1] - aud2[0]), f"{cover('audience', *aud2):.1f} of 5.0 s")
    elsewhere = cover("audience", 0, aud[0] - 0.5) + cover("audience", aud[1] + 0.5, aud2[0] - 0.5) + cover("audience", aud2[1] + 0.5, dur)
    check("no audience elsewhere", elsewhere < 1.0, f"{elsewhere:.1f} s")
    truth = (signal.resample_poly(env, 1, 4)[:n] > 0.05)
    frame = truth[:n // 960 * 960].reshape(-1, 960).mean(1) > 0.5
    got = np.zeros(len(frame), bool)
    for s in seg["segments"]:
        if s["who"] == "speaker":
            got[int(s["start"] / 0.02):int(s["end"] / 0.02)] = True
    agree = (got == frame)[50:-50].mean()
    check("speaker and pauses agree with the truth in 85% of frames", agree > 0.85, f"{100 * agree:.0f}%")
    check("A/B clips written", len(rep["ab"]) == 3 and all(os.path.isfile(os.path.join(out, c["file"])) for c in rep["ab"]))
    print(open(os.path.join(out, "report.md")).read().split("## Microphones")[0])


def event2(folder):
    dur, fan_off = 48.0, 26.0
    speaker, env = voice(dur, 3, (227, 461, 683), [150, 5000])
    sway = lambda base, amp, ph=0.0: (lambda te: base + amp * np.sin(2 * np.pi * te / 20.0 + ph))
    dl = [sway(0.0030, 0.0008), sway(0.0034, 0.0008), sway(0.0090, -0.0020), sway(0.0140, -0.0025, 0.5)]
    mics = [(0, dl[0], 1.0, 14, False, []), (0, dl[1], 0.7, 13, False, []),
            (1, dl[2], 0.5, 11, False, []), (2, dl[3], 0.4, 9, False, [])]
    devices = [(48000, 1.0, 0.0), (48000, 1 + 40e-6, -2.5), (48000, 1 - 25e-6, 1.7)]
    tl = build(folder, dur, mics, devices, [speaker], {1: 0.0, 2: 0.0}, quiet_from=fan_off)
    out = os.path.join(folder, "out2")
    if not run(tl, out, "--room", "--trim-min", "30"):
        return
    st = json.load(open(os.path.join(out, "stems.json")))
    dj = json.load(open(os.path.join(out, "delays.json")))
    check("a talker who walks is not taken for a drifting clock", st["trims"] == [],
          ", ".join(f"{t['ppm']:+.2f} ppm" for t in st["trims"]) or "no clock changed")
    ids = [m["id"] for m in st["stems"]]
    ref = ids.index(dj["reference"])
    t = np.array(dj["times"])
    worst, swing = 0.0, 1.0
    for m in dj["mics"]:
        k = ids.index(m["id"])
        want = (dl[k](t) - dl[ref](t)) * 1e3
        got = np.array([np.nan if v is None else v for v in m["delay_ms"]], float)
        ok = np.array([c is not None and c > 0 for c in m["confidence"]]) & np.isfinite(got) & (t > 2) & (t < dur - 2)
        worst = max(worst, float(np.sqrt(np.mean((got[ok] - want[ok]) ** 2))))
        if np.ptp(want) > 1:
            swing = min(swing, np.ptp(got[ok]) / np.ptp(want[ok]))
    check("the delay track follows a moving source within 0.1 ms rms", worst < 0.1, f"worst {worst:.3f} ms rms, swing followed {100 * swing:.0f}%")
    check("same-recorder microphones are marked", [m["same_clock_as_reference"] for m in dj["mics"]] == [True, False, False])
    n = st["samples"]
    tt = np.arange(n) / SR
    s48 = hear(speaker, tt, dl[ref](tt), 1.0)             # the speaker as the reference microphone hears them
    mask = (tt > 1) & (tt < dur - 1)
    mix = read_wav(os.path.join(out, "mix.wav"))[:n]
    stem = on_event_grid(read_wav(os.path.join(out, st["stems"][ref]["file"])), st["stems"][ref]["first_sample"], n)
    a, b = snr_db(stem, s48, mask, 0), snr_db(mix, s48, mask, 0)
    check("with a moving source the mix still beats the reference microphone", b > a + 1.0, f"{a:.1f} dB -> {b:.1f} dB")

    # the room's background drops 15 dB part way through: pauses must be found on both sides
    seg = json.load(open(os.path.join(out, "segments.json")))
    truth = signal.resample_poly(env, 1, 4)[:n] > 0.05
    frame = truth[:n // 960 * 960].reshape(-1, 960).mean(1) > 0.5
    got = np.zeros(len(frame), bool)
    for s in seg["segments"]:
        if s["who"] != "nobody":
            got[int(s["start"] / 0.02):int(s["end"] / 0.02)] = True
    h = int(fan_off / 0.02)
    a1, a2 = (got == frame)[50:h].mean(), (got == frame)[h:-50].mean()
    check("pauses are found while the room is loud and after it drops 15 dB (85% of frames each)", min(a1, a2) > 0.85,
          f"{100 * a1:.0f}% and {100 * a2:.0f}%")

    # room tone: exactly what the noise gate took out (no audience here, so nothing was levelled)
    plain, room = (read_wav(os.path.join(out, f))[:n] for f in ("mix_plain.wav", "room.wav"))
    err = 10 * np.log10(np.mean((plain - mix - room) ** 2) / np.mean(plain ** 2))
    quieter = 10 * np.log10(np.mean(room ** 2) / np.mean(mix ** 2))
    check("room tone is what the gate took out (mix + room = mix before the gate)", err < -60 and quieter < -6,
          f"difference {err:.0f} dB; room tone {quieter:.1f} dB against the mix")

    # the result must not depend on how many processes did the work
    out1 = os.path.join(folder, "out2b")
    if run(tl, out1, "--threads", "1", "--trim-min", "30"):
        other = read_wav(os.path.join(out1, "mix.wav"))[:n]
        d = float(np.abs(other - mix).max())
        same = json.load(open(os.path.join(out1, "delays.json")))["mics"] == dj["mics"]
        check("one process gives the same mix and delays as four", d < 1e-6 and same, f"largest difference {d:.1e}")


def event3(folder):
    global MR
    keep, MR = MR, 96000                  # a longer event: a coarser master is fine enough for it
    try:
        dur, spot = 250.0, (50.0, 120.0)
        asked = [(145.0, 149.0, 0), (160.0, 163.0, 1), (176.0, 184.0, 2), (196.0, 198.5, 0), (207.0, 213.0, 1), (226.0, 230.0, 2)]
        speaker, _ = voice(dur, 11, (227, 461, 683), [150, 5000],
                           force_off=[(a - 0.5, b + 0.5) for a, b, _ in asked] + [(spot[0] - 0.4, spot[0] + 0.4), (spot[1] - 0.4, spot[1] + 0.4)])
        people = []
        for k, tones in enumerate(((311, 577), (277, 523), (349, 619))):
            mine = [(a, b) for a, b, who in asked if who == k]
            edges = [0.0] + [t for ab in mine for t in ab] + [dur]
            people.append(voice(dur, 12 + k, tones, [200, 4000], force_on=mine, force_off=list(zip(edges[::2], edges[1::2])))[0])
        # arrival in ms and level of: the speaker, the speaker's second spot, the three people who ask
        heard = [(0, 12, (5.00, 5.00, 9.00, 11.00, 10.00), (1.0, 0.95, 0.60, 0.55, 0.62)),      # three microphones of one recorder
                 (0, 12, (5.05, 5.12, 9.20, 10.85, 10.16), (1.0, 1.00, 0.66, 0.50, 0.60)),
                 (0, 11, (4.96, 5.02, 8.82, 11.14, 9.90), (0.9, 0.90, 0.50, 0.52, 0.60)),
                 (1, 10, (14.0, 13.2, 21.0, 17.0, 23.0), (0.30, 0.31, 0.20, 0.19, 0.17)),       # two cameras
                 (2, 9, (17.0, 17.9, 23.0, 25.0, 18.0), (0.25, 0.24, 0.16, 0.15, 0.18))]
        at = lambda two: (lambda te: np.where((te > spot[0]) & (te < spot[1]), two[1], two[0]) / 1000)
        const = lambda v: (lambda te: v / 1000)
        mics = [(dev, at(ms), lv[0], snr, False, [(k + 1, const(ms[k + 2]), lv[k + 2]) for k in range(3)])
                for dev, snr, ms, lv in heard]
        devices = [(48000, 1.0, 0.0), (48000, 1 + 20e-6, -1.5), (48000, 1 - 15e-6, 1.2)]
        tl = build(folder, dur, mics, devices, [speaker] + people, {1: 0.0, 2: 0.0})
    finally:
        MR = keep
    out = os.path.join(folder, "out3")
    if not run(tl, out):
        return
    segs = json.load(open(os.path.join(out, "segments.json")))["segments"]
    marked = lambda a, b: sum(max(0.0, min(b, s["end"]) - max(a, s["start"])) for s in segs if s["who"] == "audience")
    each = [marked(a, b) / (b - a) for a, b, _ in asked]
    check("questions are found by direction alone: each at least two thirds", min(each) > 0.66,
          ", ".join(f"{100 * x:.0f}%" for x in each))
    total = sum(s["end"] - s["start"] for s in segs if s["who"] == "audience")
    extra = total - sum(marked(a - 0.5, b + 0.5) for a, b, _ in asked)
    check("the speaker is not taken for the audience, not at a second spot either (under 2 s)", extra < 2.0,
          f"{extra:.1f} s in all, {marked(*spot):.1f} s at the second spot")


def units():
    # the reverberation stand-in: bursts of noise in a room with a 0.5 s decay
    rng = np.random.default_rng(5)
    x = rng.standard_normal(40 * SR) * (np.sin(2 * np.pi * 0.8 * np.arange(40 * SR) / SR) > 0.3)
    ir = rng.standard_normal(SR) * 10 ** (-3 * np.arange(SR) / (0.5 * SR))
    wet = signal.fftconvolve(x, ir)[:len(x)]
    d = evmix.decay_time(evmix.frame_levels(wet.astype(np.float32) / np.abs(wet).max())[1])
    check("decay measure reads a 0.5 s room", d is not None and 0.35 < d < 0.7, f"{d} s")
    # a clap 30 dB over the speech is turned down alone: the speech around it keeps its level
    x = (0.1 * rng.standard_normal(20 * SR)).astype(np.float32)
    x[5 * SR:5 * SR + 400] *= 30
    g, held = evmix.hold_peaks([x, 0.5 * x], 0.89)
    check("a clap is turned down without the speech around it", np.abs(x * g).max() < 0.891 and held["seconds"] < 1.7
          and (g[:4 * SR] == 1).all() and (g[6 * SR:] == 1).all(), f"{held['seconds']} s, {held['most_db']} dB")
    # the resampler: a tone moved by a fraction of a sample
    t = np.arange(SR) / SR
    x = np.sin(2 * np.pi * 9000 * t).astype(np.float32)[:, None]
    y = evmix.interp(x, np.arange(1000, 40000) + 0.37)[:, 0]
    err = np.abs(y - np.sin(2 * np.pi * 9000 * (np.arange(1000, 40000) + 0.37) / SR)).max()
    check("interpolator error under -70 dB at 9 kHz", err < 10 ** (-70 / 20), f"{20 * np.log10(err + 1e-12):.0f} dB")


def main():
    t = time.time()
    units()
    with tempfile.TemporaryDirectory() as folder:
        event1(folder)
        event2(folder)
        event3(folder)
    print(f"{'FAILED: ' + ', '.join(FAILS) if FAILS else 'all passed'}  ({time.time() - t:.0f} s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
