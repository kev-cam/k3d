# SPDX-License-Identifier: GPL-3.0-or-later
"""A made-up event folder with the kinds of file real recorders leave behind, then evfolder.py is run on it.

  python3 tests/test_evfolder.py      needs ffmpeg and ffprobe; the camcorder checks also need exiftool

Everything is synthetic: test patterns and tones, a few seconds each. The event:
  three camcorders  one wrote a chain of three files, one a chain of two with its clock a month out,
                    one two separate clips; the recording time is written into the video stream as camcorders do
  a camera          a MOV with a creation time (UTC) and make and model, and a sound file recorded beside it
  a phone           an MP4 whose creation time is the end of the clip
  recorders         one that writes a broadcast-wave header; one with no date at all; one whose clock was never
                    set and that writes a stereo file for each pair of inputs, with mono files beside them
  screen recorders  one named by local time, one named by UTC with its sound in a second file
  derived files     sound taken out of a clip, two processed copies, mono splits, a stereo file joined from
                    mono files, a chain joined into one file, an export named in a project and one named after
                    the event
  and a file that is not media at all, and an empty one.
Two more folders hold a recorder's files that stopped at the 2 GB size limit (written as sparse files) and
single sound files, to check how events are found below a root."""
import array, datetime as dt, json, math, os, re, shutil, struct, subprocess, sys, tempfile, time

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import evfolder

tool = [sys.executable, os.path.join(here, "evfolder.py")]
D = tempfile.mkdtemp(prefix="evfolder_test_")
SRC, OUT = f"{D}/src", f"{D}/out"
E = f"{SRC}/Club/meet-2024-10"
os.makedirs(E)
bad = 0
EXIF = shutil.which("exiftool") is not None
ZONE = "America/Los_Angeles"


def check(ok, text):
    global bad
    bad += not ok
    print(("PASS  " if ok else "FAIL  ") + text, flush=True)


def ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)


def clip(path, sec, *more, size="160x90", fps=25, tone=440, audio=("-c:a", "aac")):
    ff("-f", "lavfi", "-i", f"testsrc=s={size}:r={fps}:d={sec}", "-f", "lavfi", "-i", f"sine=f={tone}:r=48000:d={sec}",
       "-c:v", "libx264", "-preset", "ultrafast", *audio, *more, path)


# ---------------------------------------------------------------- camcorder files

UUID = bytes.fromhex("17ee8c60f84d11d98cd60800200c9a66")


def bcd(n):
    return bytes([n // 10 << 4 | n % 10])


def recording_data(t, model, mode, zone=-8, tc=None):
    """The block a camcorder writes beside each picture: date, time, make, recording mode, model, and timecode
    (frame 7, with the drop-frame mark) when asked."""
    ent = [b"\x13" + bytes([0x47]) + bcd(tc % 60) + bcd(tc // 60 % 60) + bcd(tc // 3600)] if tc is not None else []
    ent += [b"\x18" + bytes([(0x20 if zone < 0 else 0) | abs(zone) << 1]) + bcd(t.year // 100) + bcd(t.year % 100) + bcd(t.month),
           b"\x19" + bcd(t.day) + bcd(t.hour) + bcd(t.minute) + bcd(t.second),
           b"\xe0\x10\x11\x01\x01", b"\xe1" + bytes([mode]) + b"\x01\x01\x01"]
    ent += [bytes([0xe2 + i // 4]) + model[i:i + 4] for i in range(0, len(model), 4)]
    body = bytes([5, 20 + 1 + sum(map(len, ent))]) + UUID + b"MDPM" + bytes([len(ent)]) + b"".join(ent) + b"\x80"
    out, zeros = bytearray(), 0
    for b in body:                                  # no start code may appear inside
        if zeros >= 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return b"\x00\x00\x00\x01\x06" + bytes(out)


def add_recording_data(raw, first, model, mode, zone=-8, tc=None):
    """Rewrite a raw H.264 stream: drop the encoder's own note, and put recording data before every keyframe,
    one second later each time (the keyframes are a second apart)."""
    cuts = [m.start() for m in re.finditer(b"\x00\x00\x01", raw)]
    out, held, n = bytearray(), bytearray(), 0
    for i, s in enumerate(cuts):
        a = s - 1 if s and raw[s - 1] == 0 else s
        e = len(raw) if i + 1 == len(cuts) else cuts[i + 1] - (raw[cuts[i + 1] - 1] == 0)
        kind = raw[s + 3] & 0x1F
        if kind == 6:
            if raw[s + 4] != 5:                     # keep picture timing; it says how the fields are ordered
                held += raw[a:e]
            continue
        if kind == 5 and raw[s + 4] & 0x80:         # first slice of a keyframe
            out += recording_data(first + dt.timedelta(seconds=n), model, mode, zone, None if tc is None else tc + n)
            n += 1
        out += held + raw[a:e]
        held.clear()
    return bytes(out)


def crc32_mpeg(data):
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b << 24
        for _ in range(8):
            crc = (crc << 1 ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else crc << 1 & 0xFFFFFFFF
    return crc


def camcorder_layout(path):
    """Camcorders carry the clock reference on a packet id of its own and label the video stream HDMV; ffmpeg
    does neither. Rewrite the program map to match."""
    b = bytearray(open(path, "rb").read())
    size, pre = (192, 4) if b[4] == 0x47 else (188, 0)
    for off in range(0, len(b) - size + 1, size):
        p = off + pre
        if b[p] != 0x47 or not b[p + 1] & 0x40 or (b[p + 1] & 0x1F) << 8 | b[p + 2] in (0, 0x11):
            continue
        q = p + 4 + (1 + b[p + 4] if b[p + 3] & 0x20 else 0)
        q += 1 + b[q]
        if b[q] != 0x02:                            # not a program map
            continue
        end = q + 3 + ((b[q + 1] & 0x0F) << 8 | b[q + 2])
        sec = bytearray(b[q:end - 4])
        sec[8:10] = bytes([0xE0 | 0x10, 0x01])      # clock reference on packet id 0x1001
        es = 12 + ((sec[10] & 0x0F) << 8 | sec[11])
        while es < len(sec) and sec[es] != 0x1B:
            es += 5 + ((sec[es + 3] & 0x0F) << 8 | sec[es + 4])
        if es < len(sec) and b[end:end + 6] == b"\xff" * 6:
            info = ((sec[es + 3] & 0x0F) << 8 | sec[es + 4]) + 6
            sec[es + 3:es + 5] = bytes([0xF0 | info >> 8, info & 0xFF])
            sec[es + 5:es + 5] = b"\x05\x04HDMV"
            n = len(sec) + 4 - 3
            sec[1:3] = bytes([sec[1] & 0xF0 | n >> 8, n & 0xFF])
        new = bytes(sec) + crc32_mpeg(bytes(sec)).to_bytes(4, "big")
        b[q:q + len(new)] = new
    open(path, "wb").write(b)


def camcorder(folder, first_number, sec, cut, when, model, mode, interlaced=False, zone=-8, tc=None):
    """Files as a camcorder writes them: one recording cut into files of `cut` seconds whose timestamps run on."""
    raw = f"{D}/raw.h264"
    ff("-f", "lavfi", "-i", f"testsrc=s=160x96:r=25:d={sec}", "-c:v", "libx264", "-preset", "ultrafast", "-g", "25",
       "-keyint_min", "25", "-sc_threshold", "0", *(("-flags", "+ilme+ildct", "-x264-params", "tff=1") if interlaced else ()),
       "-f", "h264", raw)
    data = add_recording_data(open(raw, "rb").read(), when, model, mode, zone, tc)
    open(raw, "wb").write(data)
    before = set(os.listdir(folder))
    ff("-framerate", "25", "-fflags", "+genpts", "-i", raw, "-f", "lavfi", "-i", f"sine=f=330:r=48000:d={sec}", "-c:v", "copy",
       "-c:a", "ac3", "-ac", "2", "-b:a", "96k", "-f", "segment", "-segment_time", str(cut), "-segment_format", "mpegts",
       "-segment_format_options", "mpegts_m2ts_mode=1", "-reset_timestamps", "0", "-segment_start_number", str(first_number),
       f"{folder}/%05d.MTS")
    for f in sorted(set(os.listdir(folder)) - before):
        camcorder_layout(f"{folder}/{f}")


# ---------------------------------------------------------------- sound files

def tone(freq, rate, sec, level=0.3):
    w = 2 * math.pi * freq / rate
    return array.array("h", (int(32767 * level * math.sin(w * i)) for i in range(int(rate * sec))))


def wav_bytes(channels, rate, data_bytes):
    return (b"RIFF" + struct.pack("<I", 36 + data_bytes) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, channels, rate,
            rate * 2 * channels, 2 * channels, 16) + b"data" + struct.pack("<I", data_bytes))


def write_wav(path, chans, rate, marks=0):
    """A plain WAV as simple recorders write it; `marks` adds the marks a recorder's button leaves."""
    data = array.array("h", bytes(2 * len(chans[0]) * len(chans)))
    for c, ch in enumerate(chans):
        data[c::len(chans)] = ch
    if sys.byteorder == "big":
        data.byteswap()
    cue = b""
    if marks:
        cue = struct.pack("<I", marks) + b"".join(struct.pack("<II4sIII", i + 1, i * 999, b"data", 0, 0, i * 999) for i in range(marks))
        cue = b"cue " + struct.pack("<I", len(cue)) + cue
    with open(path, "wb") as f:
        f.write(wav_bytes(len(chans), rate, 2 * len(data)) + data.tobytes() + cue)


def pad_to(path, size):
    """Grow an MP4 or MOV to a given size with an empty box at its end, as a hole."""
    n = size - os.path.getsize(path)
    with open(path, "r+b") as f:
        f.seek(0, 2)
        f.write(struct.pack(">I4sQ", 1, b"free", n))
        f.truncate(size)


def sparse_wav(path, channels, rate, data_bytes, first=b""):
    """A WAV of a given size that takes no room on disk: header, a few bytes of sound, then a hole."""
    with open(path, "wb") as f:
        f.write(wav_bytes(channels, rate, data_bytes) + first)
        f.truncate(44 + data_bytes)
    return os.stat(path).st_blocks * 512 < 1 << 24


# ---------------------------------------------------------------- the event

t0 = time.time()
camcorder(E, 1, 12, 4, dt.datetime(2024, 10, 29, 18, 0, 0), b"TESTCAM ONE ", 6, interlaced=True, tc=10 * 3600 + 20 * 60 + 30)   # 00001..00003
camcorder(E, 10, 8, 4, dt.datetime(2024, 9, 28, 19, 0, 0), b"TESTCAM TWO ", 7)                        # 00010, 00011: clock a month out
camcorder(E, 20, 3, 60, dt.datetime(2024, 10, 29, 18, 0, 20), b"TESTCAM ONE ", 7)                     # 00020
camcorder(E, 21, 3, 60, dt.datetime(2024, 10, 29, 18, 0, 30), b"TESTCAM ONE ", 7)                     # 00021
camcorder(E, 15, 3, 60, dt.datetime(2024, 10, 29, 18, 0, 40), b"TESTCAM ONE ", 7)                     # 00015: later, lower number
clip(f"{E}/MVI_0001.MOV", 6, "-fflags", "+bitexact", "-metadata", "creation_time=2024-10-30T01:00:05Z", "-metadata", "make=Testmake",
     "-metadata", "model=Testmake DSLR 5", audio=("-c:a", "pcm_s16le"))
ff("-f", "lavfi", "-i", "sine=f=520:r=48000:d=6", "-ac", "2", "-fflags", "+bitexact", f"{E}/MVI_0001.WAV")
clip(f"{E}/MVI_0002.MOV", 2, "-fflags", "+bitexact", "-metadata", "creation_time=2024-10-30T01:00:12Z", "-metadata", "make=Testmake",
     "-metadata", "model=Testmake DSLR 5", audio=("-c:a", "pcm_s16le"))       # starts as MVI_0001 ends, but is a new recording
clip(f"{E}/MVI_0000.MOV", 2, "-fflags", "+bitexact", "-metadata", "creation_time=2024-08-02T17:00:00Z", "-metadata", "make=Testmake",
     "-metadata", "model=Testmake DSLR 5", audio=("-c:a", "pcm_s16le"))       # an older clip left on the card
clip(f"{E}/MVI_0003.MOV", 2, "-fflags", "+bitexact", audio=("-c:a", "pcm_s16le"))       # the same camera's, but its data was lost
clip(f"{E}/VID_20241029_180100.mp4", 4, "-fflags", "+bitexact", "-movflags", "use_metadata_tags", "-metadata",
     "creation_time=2024-10-30T01:01:04Z", "-metadata", "com.android.version=14", fps=30, size="320x180")
ref = (17 * 3600 + 59 * 60 + 50) * 48000
ff("-f", "lavfi", "-i", "sine=f=300:r=48000:d=20", "-ac", "2", "-fflags", "+bitexact", "-write_bext", "1", "-metadata", "originator=TESTREC X1",
   "-metadata", "origination_date=2024-10-29", "-metadata", "origination_time=17:59:50", "-metadata", f"time_reference={ref}", f"{E}/TAKE_0005.wav")
ref = (18 * 3600 + 10 * 60 + 20) * 48000            # this one's header time is the end of the take
ff("-f", "lavfi", "-i", "sine=f=310:r=48000:d=10", "-ac", "2", "-fflags", "+bitexact", "-write_bext", "1", "-metadata", "originator=TESTREC X1",
   "-metadata", "origination_date=2024-10-29", "-metadata", "origination_time=18:10:30", "-metadata", f"time_reference={ref}", f"{E}/TAKE_0006.wav")
ff("-i", f"{E}/TAKE_0005.wav", "-af", "volume=0.5", "-map_metadata", "-1", f"{E}/TAKE_0005-norm.wav")
write_wav(f"{E}/ZR_0010.wav", [tone(200, 44100, 15), tone(260, 44100, 15)], 44100)
ff("-i", f"{E}/ZR_0010.wav", "-af", "volume=0.5", "-fflags", "+bitexact", f"{E}/ZR_0010-norm.wav")
a, b, c, d = tone(350, 44100, 9), tone(450, 44100, 9), tone(550, 44100, 9), tone(650, 44100, 9)
write_wav(f"{E}/000101_0003S12.wav", [a, b], 44100)
write_wav(f"{E}/000101_0003S34.wav", [c, d], 44100)
write_wav(f"{E}/000101_0003S3.wav", [c], 44100)
write_wav(f"{E}/000101_0003S4.wav", [d], 44100)
a, b, c, d = (x[:7 * 44100] for x in (b, a, d, c))
write_wav(f"{E}/000101_0004S12.wav", [a, b], 44100, marks=2)
write_wav(f"{E}/000101_0004S34.wav", [c, d], 44100)
write_wav(f"{E}/000101_0004S3.wav", [c], 44100, marks=2)
write_wav(f"{E}/000101_0004S4.wav", [d], 44100, marks=2)
ff("-i", f"{E}/00010.MTS", "-vn", "-c:a", "pcm_s16le", f"{E}/000100001.wav")
clip(f"{E}/2024-10-29 18-01-00.mkv", 10, size="320x180", fps=30)
clip(f"{E}/GMT20241030-010200_Recording_640x360.mp4", 5, "-fflags", "+bitexact", size="640x360")
ff("-f", "lavfi", "-i", "sine=f=700:r=48000:d=5", "-c:a", "aac", "-fflags", "+bitexact", f"{E}/GMT20241030-010200_Recording.m4a")
shutil.copy(f"{E}/GMT20241030-010200_Recording.m4a", f"{E}/GMT20241030-010200_Recording.mp4")       # the same sound file under another ending
clip(f"{E}/video1234567890.mp4", 5, "-fflags", "+bitexact", "-metadata", "creation_time=2024-10-30T05:00:00Z", size="640x400")   # converted four hours after the meeting
ff("-f", "lavfi", "-i", "sine=f=700:r=32000:d=5", "-c:a", "aac", "-fflags", "+bitexact", "-metadata", "creation_time=2024-10-30T05:00:00Z", f"{E}/audio1234567890.m4a")
clip(f"{E}/final-cut.mp4", 3)
clip(f"{E}/meet-2024-10-web.mp4", 4.5)
ff("-i", "concat:" + "|".join(f"{E}/0000{k}.MTS" for k in (1, 2, 3)), "-c", "copy", f"{E}/cam1.mp4")
open(f"{E}/meet-2024-10.kdenlive", "w").write('<?xml version="1.0"?>\n<mlt><playlist id="main_bin">\n'
                                              ' <property name="kdenlive:docproperties.renderurl">/somewhere/else/final-cut.mp4</property>\n</playlist></mlt>\n')
open(f"{E}/broken.mp4", "wb").write(bytes(range(256)) * 8)
open(f"{E}/empty.wav", "wb").close()
os.makedirs(f"{E}/slides")
os.makedirs(f"{E}/.cache")
os.makedirs(f"{E}/k3d")                             # this project's own results: never read as recordings
ff("-f", "lavfi", "-i", "testsrc=s=160x90:d=1", "-frames:v", "1", f"{E}/slides/page-01.jpg")
open(f"{E}/notes.txt", "w").write("notes\n")
shutil.copy(f"{E}/final-cut.mp4", f"{E}/.cache/thumb.mp4")
shutil.copy(f"{E}/final-cut.mp4", f"{E}/k3d/talk.mp4")

L = f"{SRC}/Club/long-take"
os.makedirs(L)
LIMIT = (1 << 31) - (1 << 20)
sparse = sparse_wav(f"{L}/REC_0007.wav", 2, 48000, LIMIT - 4096)
write_wav(f"{L}/REC_0008.wav", [tone(300, 48000, 2)] * 2, 48000)
sparse_wav(f"{L}/000101_0004S12.wav", 2, 44100, LIMIT, b"\1\0\2\0")       # four inputs: two stereo files, and a mono file for inputs 3 and 4
sparse_wav(f"{L}/000101_0004S34.wav", 2, 44100, LIMIT, b"\3\0\4\0")
sparse_wav(f"{L}/000101_0004S3.wav", 1, 44100, LIMIT // 2, b"\3\0")
sparse_wav(f"{L}/000101_0004S4.wav", 1, 44100, LIMIT // 2, b"\4\0")
write_wav(f"{L}/000101_0005S12.wav", [tone(300, 44100, 2), tone(400, 44100, 2)], 44100)
write_wav(f"{L}/000101_0005S34.wav", [tone(500, 44100, 2), tone(600, 44100, 2)], 44100)
write_wav(f"{L}/000101_0005S3.wav", [tone(500, 44100, 2)], 44100)
write_wav(f"{L}/000101_0005S4.wav", [tone(600, 44100, 2)], 44100)
clip(f"{L}/MVI_0101.MOV", 3, "-fflags", "+bitexact", "-movflags", "faststart", "-metadata", "creation_time=2024-10-30T01:20:00Z", "-metadata", "make=Testmake",
     "-metadata", "model=Testmake DSLR 5", audio=("-c:a", "pcm_s16le"))
pad_to(f"{L}/MVI_0101.MOV", (1 << 32) - (1 << 20))                           # a camera file that stopped at 4 GB, and the one after it
clip(f"{L}/MVI_0102.MOV", 2, "-fflags", "+bitexact", "-metadata", "creation_time=2024-10-30T01:20:03Z", "-metadata", "make=Testmake",
     "-metadata", "model=Testmake DSLR 5", audio=("-c:a", "pcm_s16le"))
Z, T = f"{SRC}/Club/fair-2024", f"{SRC}/Club/open-day"       # no date in the names: the cameras must settle it
os.makedirs(Z)
os.makedirs(T)
camcorder(Z, 1, 2, 60, dt.datetime(2024, 6, 7, 10, 0, 0), b"TESTCAM ONE ", 6)
camcorder(Z, 40, 4, 60, dt.datetime(2024, 5, 7, 10, 0, 0), b"TESTCAM TWO ", 7, zone=8)       # a month out, and set to a zone far away
camcorder(T, 1, 4, 60, dt.datetime(2024, 6, 7, 10, 0, 0), b"TESTCAM ONE ", 6)
camcorder(T, 40, 2, 60, dt.datetime(2024, 5, 7, 10, 0, 0), b"TESTCAM TWO ", 7)               # a month out, and nothing to say which is right
clip(f"{L}/MVI_0201.MOV", 3, "-fflags", "+bitexact", "-movflags", "faststart", "-metadata", "creation_time=2024-10-30T01:30:00Z", "-metadata", "make=Testmake",
     "-metadata", "model=Testmake DSLR 5", audio=("-c:a", "pcm_s16le"))
pad_to(f"{L}/MVI_0201.MOV", (1 << 32) - (1 << 20))                           # stopped at 4 GB too, but the next clip was started by hand 3 s later
clip(f"{L}/MVI_0202.MOV", 2, "-fflags", "+bitexact", "-metadata", "creation_time=2024-10-30T01:30:06Z", "-metadata", "make=Testmake",
     "-metadata", "model=Testmake DSLR 5", audio=("-c:a", "pcm_s16le"))
M, P = f"{SRC}/Club/multi", f"{SRC}/Club/pair"
os.makedirs(f"{M}/quiet")                       # a multitrack recorder: one file per input, two of them silent and put aside
quiet = array.array("h", bytes(2 * 8000 * 12))
write_wav(f"{M}/TRK-000.WAV", [tone(300, 8000, 12)], 8000)
write_wav(f"{M}/TRK-001.WAV", [tone(400, 8000, 12)], 8000)
write_wav(f"{M}/quiet/TRK-002.WAV", [quiet], 8000)
write_wav(f"{M}/quiet/TRK-003.WAV", [quiet], 8000)
ff("-i", f"{M}/TRK-001.WAV", "-c:a", "flac", f"{M}/TRK-001.flac")          # a packed copy of one track: not a fifth track
ff("-i", f"{M}/TRK-000.WAV", "-t", "7", "-c:a", "aac", "-fflags", "+bitexact", f"{M}/TRK-000+1.m4a")      # a cut of the tracks, compressed
ff("-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=3", "-c:v", "libx264", "-preset", "ultrafast", "-fflags", "+bitexact",
   f"{M}/202410291801_05.mp4")                  # a capture box: no sound, named by date and time
for k, (sub, when, tc, mode) in enumerate((("s1/cam1", 0, 3600, 6), ("s1/cam2", 1, 7200, 6), ("s2/cam2", 3600, 7204, 6), ("s2/cam1", 3601, 3604, 6),
                                          ("s1/cam3", 0, None, 7), ("s1/cam4", 1, None, 7), ("s2/cam4", 3600, None, 7), ("s2/cam3", 3601, None, 7))):
    os.makedirs(f"{P}/{sub}")                   # four cameras of one kind, two sessions; every card starts at 00000
    camcorder(f"{P}/{sub}", 0, 4, 60, dt.datetime(2024, 10, 29, 10, 0, 0) + dt.timedelta(seconds=when), b"TESTCAM ONE ", mode, tc=tc)
ff("-f", "lavfi", "-i", "testsrc=s=160x90:r=25:d=4", "-c:v", "libx264", "-preset", "ultrafast", "-fflags", "+bitexact",
   f"{P}/202410301000_05.mp4")                  # a capture box whose clock is a day ahead: once without sound,
clip(f"{P}/202410301000_12.mp4", 4, "-fflags", "+bitexact", fps=24)        # once with, and at another frame rate
for sub in ("Club/old/A+V", "Solo", "Fest/2025/Sunday"):
    os.makedirs(f"{SRC}/{sub}")
    write_wav(f"{SRC}/{sub}/take_001.wav", [tone(300, 8000, 1)], 8000)
clip(f"{SRC}/Fest/2025/Sunday/The Fest of 2025 small size.mp4", 3, "-fflags", "+bitexact", "-metadata", "creation_time=2025-06-01T20:00:00Z",
     size="426x240")                            # named by a person after the event: a delivered copy, not a device's file
ff("-f", "lavfi", "-i", "testsrc=s=352x240:r=30000/1001:d=1", "-f", "lavfi", "-i", "sine=f=440:r=48000:d=1", "-c:v", "mpeg2video", "-b:v", "1500k",
   "-c:a", "mp2", "-f", "vob", f"{D}/one.vob")  # a disc's program stream put together from pieces: the timestamps start again and again
with open(f"{SRC}/Fest/2025/Sunday/disc.vob", "wb") as vob:
    vob.write(open(f"{D}/one.vob", "rb").read() * 400)
os.remove(f"{D}/one.vob")
W, AWAY = f"{SRC}/Club/walk", f"{D}/away/card"   # an event whose camcorder files were put away in another tree
os.makedirs(W)
os.makedirs(AWAY)
for hhmm, rate in (("1801", 30), ("1805", 29)):                      # two clips of one phone: its frame rate wanders
    clip(f"{W}/VID_20241029_{hhmm}00.mp4", 4, "-fflags", "+bitexact", "-movflags", "use_metadata_tags", "-metadata",
         f"creation_time=2024-10-30T01:{hhmm[2:]}:04Z", "-metadata", "com.android.version=14", fps=rate, size="320x180")
camcorder(AWAY, 1, 8, 4, dt.datetime(2024, 10, 29, 18, 1, 0), b"TESTCAM ONE ", 6)
json.dump({"Club/walk": [f"{AWAY}/00001.MTS", f"{AWAY}/00002.MTS"], "Club/nowhere": ["/nowhere/a.mp4"]}, open(f"{D}/more.json", "w"))
print(f"made the test folders in {time.time() - t0:.0f} s: {D}", flush=True)

# ---------------------------------------------------------------- run

run = subprocess.run(tool + ["--all", SRC, "--outdir", OUT, "--verify", "--stills", "--slack", "4", "--tz", ZONE,
                             "--more", f"{D}/more.json"], capture_output=True, text=True)
if run.returncode or not os.path.exists(f"{OUT}/Club__meet-2024-10.json"):
    print(run.stdout[-3000:], run.stderr[-3000:])
    print("FAIL  evfolder.py did not run")
    sys.exit(1)
names = sorted(os.listdir(OUT))
check(names == ["Club__fair-2024.json", "Club__long-take.json", "Club__meet-2024-10.json", "Club__multi.json", "Club__old.json", "Club__open-day.json",
                "Club__pair.json", "Club__walk.json", "Fest__2025.json", "Solo.json"],
      "events found below a root and named by their folders: " + " ".join(n[:-5] for n in names))
j = json.load(open(f"{OUT}/Club__meet-2024-10.json"))
F = {f["file"]: f for f in j["files"]}
R = {}
for r in j["recordings"]:
    for f in r["files"]:
        R[f] = r
devs = {d["id"]: d for d in j["devices"]}
tl = j["timeline"]
near = lambda x, y, tol=0.05: x is not None and abs(x - y) <= tol

# 1. every file: length, streams, picture, frame rate, interlacing, sound, its own timestamps
f = F["00002.MTS"]
check(j["event"] == "Club/meet-2024-10" and len(F) == 39 and j["projects"] == ["meet-2024-10.kdenlive"]
      and j["other_files"] == {"stills": 1, "documents": 1, "other": 0, "skipped": 2},
      f"{len(F)} media files listed; project, still, document and hidden files counted apart: {j['other_files']}")
v, au = f.get("video", {}), (f.get("audio") or [{}])[0]
check(near(f["duration"], 4) and near(f["start"], 5.4) and near(f["video_start"], 5.4) and near(f["audio_start"], 5.4)
      and (v.get("codec"), v.get("width"), v.get("height"), v.get("fps"), v.get("avg_frame_rate")) == ("h264", 160, 96, 25.0, "25/1")
      and (au.get("codec"), au.get("channels"), au.get("rate")) == ("ac3", 2, 48000) and f["container"] == "mpegts" and f["kind"] == "video",
      f"camcorder file: {f['duration']:.2f} s from {f['start']:.2f} s, {v.get('codec')} {v.get('width')}x{v.get('height')} at {v.get('fps')}, "
      f"{au.get('codec')} {au.get('channels')} ch {au.get('rate')} Hz")
check(v.get("interlaced") is True and v.get("field_order") in ("tt", "bb") and F["00010.MTS"]["video"].get("interlaced") is False,
      f"interlacing: {v.get('field_order')} for the interlaced camcorder, {F['00010.MTS']['video'].get('field_order')} for the other")
w = F["000101_0003S3.wav"]
check(w["kind"] == "audio" and near(w["duration"], 9, 0.001) and w["audio"][0]["channels"] == 1 and w["audio"][0]["rate"] == 44100
      and w["audio"][0]["bits"] == 16 and w["audio"][0]["samples"] == 9 * 44100 and w["wav"]["data_offset"] == 44,
      f"sound file: {w['duration']} s, {w['audio'][0]['channels']} ch {w['audio'][0]['rate']} Hz, {w['audio'][0].get('samples')} samples")

# 2. recording time and device written in the files
m = F["MVI_0001.MOV"]
check(m["time"]["start"] == "2024-10-29T18:00:05" and m["time"]["source"] == "quicktime" and m["time"]["zone"] == "UTC"
      and m["device"].get("make") == "Testmake" and m["device"].get("model") == "Testmake DSLR 5",
      f"MOV: creation time {m['time']['raw']} read as UTC = {m['time']['start']} local; {m['device'].get('model')}")
p = F["VID_20241029_180100.mp4"]
check(p["time"]["start"] == "2024-10-29T18:01:00" and p["device"].get("make") == "Android" and any("closed" in n for n in p["time"].get("notes", [])),
      f"phone clip: starts {p['time']['start']}; its creation time ({p['time']['raw']}) is the end")
x = F["TAKE_0005.wav"]
check(x["time"]["start"] == "2024-10-29T17:59:50" and x["time"]["source"] == "bext" and x["device"].get("originator") == "TESTREC X1"
      and x["wav"]["bext"]["time_reference"] == (17 * 3600 + 59 * 60 + 50) * 48000 and x["wav"]["bext"]["date"] == "2024-10-29",
      f"broadcast-wave header: {x['time']['start']} by {x['device'].get('originator')}, time reference {x['wav']['bext']['time_reference']}")
x = F["TAKE_0006.wav"]
check(x["time"]["start"] == "2024-10-29T18:10:20" and any("closed" in n for n in x["time"].get("notes", [])),
      f"broadcast-wave header written at the end of a take: start {x['time']['start']} taken from the time reference")
if EXIF:
    c1, c3, c10 = F["00001.MTS"], F["00003.MTS"], F["00010.MTS"]
    check(c1["time"]["start"] == "2024-10-29T18:00:00" and c3["time"]["start"] == "2024-10-29T18:00:08" and c1["time"]["source"] == "avchd"
          and c1["time"]["zone"] == "-08:00" and c1["device"].get("make") == "Canon" and c1["device"].get("mode") == "FXP"
          and c1["device"].get("model") == "TESTCAM ONE" and c10["device"].get("model") == "TESTCAM TWO" and c10["device"].get("mode") == "MXP",
          f"camcorder: time in the video stream {c1['time']['start']} and {c3['time']['start']}; {c1['device'].get('make')} "
          f"{c1['device'].get('model')} {c1['device'].get('mode')}")
    check(c1["device"].get("timecode") == "10:20:30;07" and c3["device"].get("timecode") == "10:20:38;07" and "timecode" not in c10["device"]
          and devs[R["00001.MTS"]["device"]].get("first_timecode") == "10:20:30;07",
          f"camcorder timecode, with its drop-frame mark taken out of the frame count: {c1['device'].get('timecode')}")
else:
    print("SKIP  exiftool is not installed: the camcorder recording time and the chain and clock checks that need it are left out")
y = F["000101_0003S12.wav"]
check(y["time"] == {"day": "2000-01-01", "source": "name", "raw": "000101_0003"} and "time" not in F["ZR_0010.wav"],
      "recorder with only a date in its file names: day 2000-01-01; recorder with no date: none")

if EXIF:
    z = json.load(open(f"{OUT}/Club__fair-2024.json"))
    zc = {f: r["clock"] for r in z["recordings"] for f in r["files"]}
    zd = {d["id"]: d for d in z["devices"]}
    far = next(d for d in z["devices"] if d.get("zone") == "+08:00")
    check(zc == {"00001.MTS": "ok", "00040.MTS": "off"} and "another time zone" in far.get("clock_note", "") and "31 days before" in far["clock_note"]
          and z["timeline"]["day"] == "2024-06-07" and len(z["clock_problems"]) == 1 and not z["warnings"],
          "two cameras a month apart and no date in the folder name: the one set to a far-off time zone is the one marked off")
    z = json.load(open(f"{OUT}/Club__open-day.json"))
    zc = {f: r["clock"] for r in z["recordings"] for f in r["files"]}
    check(zc == {"00001.MTS": "unchecked", "00040.MTS": "another day"} and any("disagree" in w for w in z["warnings"])
          and z["timeline"]["day"] == "2024-06-07" and z["timeline"].get("other_days") == ["2024-05-07"] and z["timeline"]["span_hours"] < 1,
          "two cameras a month apart and nothing to settle it: a warning, and the larger part is kept as the event")

wj = json.load(open(f"{OUT}/Club__walk.json"))
phones = [d for d in wj["devices"] if d["kind"] == "phone"]
rates = sorted({f["video"]["fps"] for f in wj["files"] if f["file"].startswith("VID_")})
check(len(phones) == 1 and len(phones[0]["recordings"]) == 2 and len(rates) == 2,
      f"two clips of one phone are one device though its frame rate wanders ({rates})")
away = [f for f in wj["files"] if f.get("elsewhere")]
wr = {f: r for r in wj["recordings"] for f in r["files"]}
check([f["file"] for f in away] == [f"{AWAY}/00001.MTS", f"{AWAY}/00002.MTS"] and wr[f"{AWAY}/00001.MTS"] is wr[f"{AWAY}/00002.MTS"]
      and wr[f"{AWAY}/00001.MTS"]["role"] == "camera" and near(wr[f"{AWAY}/00001.MTS"]["duration"], 8, 0.1) and wj["folder"] == W
      and "2 of the files are kept somewhere else" in run.stdout and (not EXIF or wj["timeline"]["cameras_at_once"] == 2),
      "--more: a recording kept in another tree is described with its event, by its full path: one recording of two files, a second camera on the timeline")

fj = json.load(open(f"{OUT}/Fest__2025.json"))
fr = {f: r for r in fj["recordings"] for f in r["files"]}
ff_ = {f["file"]: f for f in fj["files"]}
r = fr["Sunday/The Fest of 2025 small size.mp4"]
check(r["role"] == "derived" and r["confidence"] == "low" and "as a person names a file" in r["why"][0],
      "a video named in words after the event, with nothing that says what made it: a delivered copy (low), not a screen recording")
vob = ff_["Sunday/disc.vob"]
check(any("length in doubt" in x for x in vob["problems"]) and vob["duration"] < 5 and "length in doubt" in run.stdout,
      f"a disc's program stream whose timestamps start again: its length ({vob['duration']:.1f} s for {vob['size'] / 1e6:.0f} MB) is reported as in doubt")
m = json.load(open(f"{OUT}/Club__multi.json"))
mr = {f: r for r in m["recordings"] for f in r["files"]}
r = mr["TRK-000.WAV"]
check(len(m["recordings"]) == 4 and sorted(map(tuple, r.get("tracks", []))) == [("TRK-000.WAV",), ("TRK-001.WAV",), ("quiet/TRK-002.WAV",), ("quiet/TRK-003.WAV",)]
      and r["role"] == "sound" and near(r["duration"], 12) and near(m["timeline"]["recorded_hours"]["sound"] * 3600, 12, 0.5),
      f"a multitrack recorder's files (same length to the sample) are one recording of {len(r.get('tracks', []))} tracks; two silent ones are not called copies")
ok = all(mr[f]["role"] == "derived" and mr[f]["derived"]["kind"] == "processed copy" and mr[f]["derived"]["from"] == [src]
         for f, src in (("TRK-001.flac", "TRK-001.WAV"), ("TRK-000+1.m4a", "TRK-000.WAV")))
check(ok, "a packed copy of a track, and a shorter compressed file named after one, are copies and not tracks or recordings")
r = mr["202410291801_05.mp4"]
check(r["role"] == "screen" and r["confidence"] == "medium" and r.get("start") == "2024-10-29T18:01:05",
      f"a video with no sound, named by date and time, is a screen capture: {r['role']}, starts {r.get('start')}")
if EXIF:
    pj = json.load(open(f"{OUT}/Club__pair.json"))
    pd = {f: r["device"] for r in pj["recordings"] for f in r["files"]}
    box = [d for d in pj["devices"] if d["kind"] == "screen"]
    check(len(box) == 1 and len(box[0]["recordings"]) == 2 and pj["timeline"]["apart"] == [{"device": box[0]["id"], "hours": 23.0}]
          and any("23 h after the other recorders" in w for w in pj["warnings"]),
          "a capture box is one device whatever its frame rate and sound; its clock, a day out, is pointed at: it never ran with the cameras")
    check(len(pj["devices"]) == 5 and pd["s1/cam1/00000.MTS"] == pd["s2/cam1/00000.MTS"] != pd["s1/cam2/00000.MTS"] == pd["s2/cam2/00000.MTS"],
          "two cameras of one kind over two sessions: each second recording goes to the camera whose timecode it carries on")
    check(pd["s1/cam3/00000.MTS"] == pd["s2/cam3/00000.MTS"] != pd["s1/cam4/00000.MTS"] == pd["s2/cam4/00000.MTS"],
          "and with no timecode, to the camera whose folder is named alike")

# 3. recordings: chains and side-by-side files; the sound file that goes with a clip
ra, rb = R["00001.MTS"], R["00010.MTS"]
if EXIF:
    check(ra["files"] == ["00001.MTS", "00002.MTS", "00003.MTS"] and ra.get("join") == "timestamps" and near(ra["duration"], 12, 0.1)
          and rb["files"] == ["00010.MTS", "00011.MTS"] and rb.get("join") == "timestamps"
          and all(near(F[f]["at"], F[f]["start"] - F["00001.MTS"]["start"], 0.001) for f in ra["files"]) and near(F["00003.MTS"]["at"], 8, 0.01)
          and R["00020.MTS"]["files"] == ["00020.MTS"] and R["00021.MTS"]["files"] == ["00021.MTS"],
          f"chains by timestamps: {len(ra['files'])} files ({ra['duration']:.1f} s) and {len(rb['files'])} files, kept apart though alike; two single clips")
ry = R["000101_0003S12.wav"]
check(R["MVI_0002.MOV"]["files"] == ["MVI_0002.MOV"] and R["MVI_0001.MOV"]["files"] == ["MVI_0001.MOV"]
      and R["MVI_0002.MOV"]["device"] == R["MVI_0001.MOV"]["device"],
      "a clip that starts as the one before ends is still its own recording when that one is far from the size limit")
check(ry.get("tracks") == [["000101_0003S12.wav"], ["000101_0003S34.wav"]] and near(ry["duration"], 9, 0.001),
      f"recorder's side-by-side files are one recording: {ry.get('tracks')}")
rs = R["MVI_0001.WAV"]
check(rs.get("sound_of") == "MVI_0001.MOV" and rs["role"] == "sound"
      and R["MVI_0001.MOV"].get("sidecars") == [{"file": "MVI_0001.WAV", "of": "MVI_0001.MOV", "kind": "recorded with the clip"}]
      and rs.get("device") == R["MVI_0001.MOV"].get("device"),
      f"sound file beside a clip attached to it: {rs.get('sound_of')}")
rz = R["GMT20241030-010200_Recording.m4a"]
rc = R["GMT20241030-010200_Recording.mp4"]
check(rz.get("sound_of") == "GMT20241030-010200_Recording_640x360.mp4" and rz["role"] == "screen"
      and rc["role"] == "derived" and rc["derived"]["kind"] == "identical copy" and rc["derived"]["from"] == ["GMT20241030-010200_Recording.m4a"],
      "screen recorder's sound file attached to its picture file; a second copy of it under another ending is a copy, and only that")

# 4. what each recording is
roles = {f: r["role"] for f, r in R.items()}
cams = ["00001.MTS", "00010.MTS", "00015.MTS", "00020.MTS", "00021.MTS", "MVI_0001.MOV", "MVI_0002.MOV", "VID_20241029_180100.mp4"]
lost = R["MVI_0003.MOV"]
check(lost["role"] == "camera" and lost["confidence"] == "medium" and lost["device"] == R["MVI_0001.MOV"]["device"] and lost["clock"] == "none"
      and "in sequence" in lost["why"][0], "a clip with no camera data, numbered among a camera's clips, is put down to that camera: " + lost["why"][0][:48])
check(all(roles[f] == "camera" and R[f]["confidence"] == "high" for f in cams),
      "cameras: " + ", ".join(f"{f} {roles[f]}" for f in cams))
snd = ["TAKE_0005.wav", "TAKE_0006.wav", "ZR_0010.wav", "000101_0003S12.wav", "000101_0004S12.wav"]
check(all(roles[f] == "sound" for f in snd) and R["TAKE_0005.wav"]["confidence"] == "high" and R["ZR_0010.wav"]["confidence"] == "medium"
      and R["000101_0004S12.wav"]["confidence"] == "high",
      "sound recorders: " + ", ".join(f"{f} {roles[f]}/{R[f]['confidence']}" for f in snd))
scr = ["2024-10-29 18-01-00.mkv", "GMT20241030-010200_Recording_640x360.mp4"]
check(all(roles[f] == "screen" for f in scr) and R[scr[0]].get("start") == "2024-10-29T18:01:00" and R[scr[1]].get("start") == "2024-10-29T18:02:00",
      f"screen recordings: starts {R[scr[0]].get('start')} (local time in the name) and {R[scr[1]].get('start')} (UTC in the name)")


def derived(f, kind, frm, sure=("high",), checked=None):
    r = R[f]
    d = r.get("derived", {})
    src = d.get("from")
    ok = (r["role"] == "derived" and d.get("kind") == kind and r["confidence"] in sure and (frm is None or src == frm)
          and (checked is None or d.get("checked") in checked))
    check(ok, f"derived: {f}: {d.get('kind')}, {r['confidence']}" + (f", checked: {d['checked']}" if d.get("checked") else "")
          + f" ({r['why'][0][:90]})")


derived("000100001.wav", "sound taken from a clip", ["00010.MTS"], ("high", "medium"))
derived("TAKE_0005-norm.wav", "processed copy", ["TAKE_0005.wav"], checked=("same sound at another level",))
derived("ZR_0010-norm.wav", "processed copy", ["ZR_0010.wav"], checked=("same sound at another level",))
derived("000101_0003S3.wav", "mono split", ["000101_0003S34.wav"], checked=("same samples",))
derived("000101_0003S4.wav", "mono split", ["000101_0003S34.wav"], checked=("same samples",))
derived("000101_0004S34.wav", "joined from mono files", ["000101_0004S3.wav", "000101_0004S4.wav"], checked=("same samples",))
check(R["000101_0004S12.wav"].get("tracks") == [["000101_0004S12.wav"], ["000101_0004S3.wav"], ["000101_0004S4.wav"]],
      "where the mono files carry the recorder's marks they are kept as the source, and the stereo file is the copy")
derived("final-cut.mp4", "finished export", ["meet-2024-10.kdenlive"])
derived("meet-2024-10-web.mp4", "finished export", None, ("medium", "high"))
if EXIF:
    derived("cam1.mp4", "joined copy", ra["id"])
check(roles["broken.mp4"] == "unknown" and roles["empty.wav"] == "unknown" and F["broken.mp4"]["problems"] and F["empty.wav"]["problems"],
      f"files that are not media are reported, not guessed at: {F['broken.mp4']['problems'][0][:60]}")
check(R["00010.MTS"].get("sidecars", [{}])[0].get("kind") == "sound taken from the clip", "a clip lists the sound that was taken from it")

# clocks
clock = {f: R[f].get("clock") for f in R}
if EXIF:
    d = devs[rb["device"]]
    check(clock["00010.MTS"] == "off" and "31 days before" in d.get("clock_note", "") and clock["00001.MTS"] == "ok" and clock["MVI_0001.MOV"] == "ok"
          and any("31 days before" in p for p in j["clock_problems"]),
          f"camcorder clock a month out is flagged: {d.get('clock_note')}")
    check(ra["device"] != rb["device"] != R["00020.MTS"]["device"] != ra["device"] and R["00020.MTS"]["device"] == R["00021.MTS"]["device"]
          and devs[R["00020.MTS"]["device"]]["recordings"] == [R["00020.MTS"]["id"], R["00021.MTS"]["id"], R["00015.MTS"]["id"]]
          and sum(d["kind"] in ("camera", "phone") for d in j["devices"]) == 5 and devs[R["VID_20241029_180100.mp4"]["device"]]["kind"] == "phone",
          "devices: three camcorders told apart, clips put down to one of them, five cameras in all")
    check(R["00015.MTS"]["device"] == R["00020.MTS"]["device"] and devs[R["00020.MTS"]["device"]].get("number_runs") == [[20, 21], [15, 15]]
          and devs[ra["device"]].get("number_runs") == [[1, 3]] and devs[ra["device"]].get("zone") == "-08:00",
          "file numbers that start again on the same camera are reported as a second run (another card)")
check(clock["000101_0003S12.wav"] == "unset" and R["000101_0003S12.wav"]["device"] == R["000101_0004S12.wav"]["device"]
      and any("never set" in p for p in j["clock_problems"]) and clock["ZR_0010.wav"] == "none" and clock["TAKE_0005.wav"] == "ok",
      "recorder dated 2000 is flagged as never set; a recorder with no date is marked as having none")
check(clock["MVI_0000.MOV"] == "another day" and clock["MVI_0001.MOV"] == "ok" and devs[R["MVI_0001.MOV"]["device"]]["clock"] == "ok"
      and tl.get("other_days") == ["2024-08-02"] and R["MVI_0000.MOV"]["id"] in tl["placed"],
      "an older clip left on a camera's card is another day, not a wrong clock, and does not stretch the event")
rv = R["video1234567890.mp4"]
check(rv["role"] == "screen" and rv["clock"] == "converted" and R["audio1234567890.m4a"].get("sound_of") == "video1234567890.mp4"
      and rv["id"] not in tl["placed"] and "convert" in rv.get("clock_note", ""),
      "a meeting recording converted hours later: its time is not taken as the time of the meeting")
check(len(j["clock_problems"]) == (2 if EXIF else 1), f"{len(j['clock_problems'])} clock problems reported")

# 5. timeline
hrs = tl["recorded_hours"]
check(near(hrs["camera"] * 3600, 45, 1) and near(hrs["sound"] * 3600, 61, 1) and near(hrs["screen"] * 3600, 20, 1)
      and near(hrs["source"], hrs["camera"] + hrs["sound"] + hrs["screen"], 0.0002),
      f"hours recorded: camera {hrs['camera'] * 3600:.0f} s (45), sound {hrs['sound'] * 3600:.0f} s (61), screen {hrs['screen'] * 3600:.0f} s (20); "
      "copies and attached sound files not counted")
if EXIF:
    check(tl["cameras_at_once"] == 2 and tl["cameras_at_once_possible"] == 3,
          f"cameras at once: {tl['cameras_at_once']} by the clocks, {tl['cameras_at_once_possible']} with the camera whose clock is out")
    pairs = {(a, b): s for a, b, s in tl["could_overlap"]}
    ida, idm, idx = ra["id"], R["MVI_0001.MOV"]["id"], R["TAKE_0005.wav"]["id"]
    ov = lambda a, b: pairs.get((a, b), pairs.get((b, a)))
    check(near(ov(ida, idm), 6, 1) and near(ov(ida, idx), 10, 1) and near(ov(idx, idm), 5, 1) and ov(ida, R["00020.MTS"]["id"]) is None
          and rb["id"] not in tl["placed"] and ida in tl["placed"],
          f"overlaps by the clocks: chain and MOV {ov(ida, idm)} s, chain and recorder {ov(ida, idx)} s; the camera with the wrong clock is not placed")
    check(tl["start"] == "2024-10-29T17:59:50" and tl["end"] == "2024-10-29T18:10:30" and len(tl["blocks"]) == 2 and tl["day"] == "2024-10-29"
          and {u["id"] for u in tl["unplaced"]} == {rb["id"], R["000101_0003S12.wav"]["id"], R["000101_0004S12.wav"]["id"], R["ZR_0010.wav"]["id"], R["MVI_0003.MOV"]["id"], R["video1234567890.mp4"]["id"]},
          f"timeline {tl['start']} to {tl['end']}; {len(tl['unplaced'])} recordings left off it, each with a reason")
check("clock problem" in run.stdout and "Club/meet-2024-10" in run.stdout and "cameras at once" in run.stdout, "a table is printed")
check(j.get("stills", {}).get("count") == 1, "--stills lists the still pictures")

# the 2 GB limit, as sparse files
k = json.load(open(f"{OUT}/Club__long-take.json"))
KR = {f: r for r in k["recordings"] for f in r["files"]}
if sparse:
    r1, r2 = KR["REC_0007.wav"], KR["000101_0004S12.wav"]
    check(r1["files"] == ["REC_0007.wav", "REC_0008.wav"] and r1.get("join") == "size limit" and near(r1["duration"], (LIMIT - 4096) / 192000 + 2, 0.01)
          and r2.get("join") == "size limit" and r2.get("tracks") == [["000101_0004S12.wav", "000101_0005S12.wav"], ["000101_0004S34.wav", "000101_0005S34.wav"]]
          and KR["000101_0004S3.wav"]["files"] == ["000101_0004S3.wav", "000101_0005S3.wav"] and KR["000101_0004S3.wav"]["role"] == "derived"
          and KR["000101_0005S4.wav"]["files"] == ["000101_0004S4.wav", "000101_0005S4.wav"] and KR["000101_0005S4.wav"]["derived"]["kind"] == "mono split"
          and r1["role"] == r2["role"] == "sound" and len(k["recordings"]) == 7,
          f"sound files that stopped at the 2 GB limit are joined to the next take: {r1['files']}, and {len(r2.get('tracks', []))} tracks side by side")
    r3 = KR["MVI_0101.MOV"]
    check(r3["files"] == ["MVI_0101.MOV", "MVI_0102.MOV"] and r3.get("join") == "recording time" and near(r3["duration"], 5, 0.1) and r3["role"] == "camera",
          f"a camera file that stopped at the 4 GB limit is joined to the next by the embedded times: {r3['files']}")
    check(KR["MVI_0201.MOV"]["files"] == ["MVI_0201.MOV"] and KR["MVI_0202.MOV"]["files"] == ["MVI_0202.MOV"],
          "but not to a clip that was started three seconds after it stopped")
else:
    print("SKIP  this temp folder cannot hold sparse files: the 2 GB size-limit check is left out")

# without exiftool: still runs, says what is missing
os.makedirs(f"{D}/bin")
os.symlink(shutil.which("ffprobe"), f"{D}/bin/ffprobe")
run2 = subprocess.run(tool + [E, "--root", SRC, "-o", f"{D}/plain.json", "--tz", ZONE], capture_output=True, text=True,
                      env={**os.environ, "PATH": f"{D}/bin"})
j2 = json.load(open(f"{D}/plain.json")) if os.path.exists(f"{D}/plain.json") else {"recordings": [], "warnings": [], "helpers": {}}
R2 = {f: r for r in j2["recordings"] for f in r["files"]}
check(run2.returncode == 0 and j2["helpers"].get("exiftool") is False and any("exiftool" in w for w in j2["warnings"])
      and R2["00001.MTS"]["files"] == ["00001.MTS", "00002.MTS", "00003.MTS"] and R2["00001.MTS"]["role"] == "camera"
      and R2["MVI_0001.MOV"]["role"] == "camera" and R2["MVI_0001.MOV"].get("start") == "2024-10-29T18:00:05"
      and R2["TAKE_0005.wav"].get("start") == "2024-10-29T17:59:50" and "start" not in R2["00001.MTS"],
      "without exiftool: runs, warns, still finds the chain, the MOV's time and the recorder's; camcorder times are missing")

# --cache: a second run reads nothing from the recordings (here: ffprobe is replaced by one that always fails)
same = lambda x, y: all(x.get(k) == y.get(k) for k in ("files", "recordings", "devices", "timeline", "clock_problems", "stills"))
args = [E, "--root", SRC, "--tz", ZONE, "--slack", "4", "--stills", "--cache", f"{D}/cache"]
run4 = subprocess.run(tool + args + ["-o", f"{D}/c1.json"], capture_output=True, text=True)
os.makedirs(f"{D}/nobin")
open(f"{D}/nobin/ffprobe", "w").write("#!/bin/sh\nexit 1\n")
os.chmod(f"{D}/nobin/ffprobe", 0o755)
run5 = subprocess.run(tool + args + ["-o", f"{D}/c2.json"], capture_output=True, text=True, env={**os.environ, "PATH": f"{D}/nobin"})
c1, c2 = (json.load(open(f"{D}/{n}.json")) if os.path.exists(f"{D}/{n}.json") else {} for n in ("c1", "c2"))
check(run4.returncode == 0 and run5.returncode == 0 and c1 and same(c1, c2) and not c2.get("warnings") and len(c1["recordings"]) == len(j["recordings"]),
      "--cache: a second run with no working ffprobe or exiftool gives the same result from the cache")
os.utime(f"{E}/ZR_0010.wav", ns=(1, 1))
run6 = subprocess.run(tool + args + ["-o", f"{D}/c3.json"], capture_output=True, text=True, env={**os.environ, "PATH": f"{D}/nobin"})
c3 = json.load(open(f"{D}/c3.json")) if os.path.exists(f"{D}/c3.json") else {"files": []}
check([f.get("problems") for f in c3["files"] if f["file"] == "ZR_0010.wav"] == [["cannot be read: not a media file"]],
      "--cache: a file whose date has changed is read again")

# --skip-done leaves finished events alone
before = {n: os.stat(f"{OUT}/{n}").st_mtime_ns for n in names}
run3 = subprocess.run(tool + ["--all", SRC, "--outdir", OUT, "--skip-done"], capture_output=True, text=True)
check(run3.returncode == 0 and run3.stdout.count("already described") == len(names) and before == {n: os.stat(f"{OUT}/{n}").st_mtime_ns for n in names},
      "--skip-done: events already described are not read again")

# small parts
P, N = evfolder.parse_dt, evfolder.name_time
check(P("2024:10:29 18:18:50-08:00 DST") == (dt.datetime(2024, 10, 29, 18, 18, 50), "-08:00 DST") and P("0000:00:00 00:00:00") == (None, None)
      and P("1904:01:01 00:00:00") == (None, None) and P("2017-02-24T03:11:54.000000Z") == (dt.datetime(2017, 2, 24, 3, 11, 54), "UTC"),
      "dates: camcorder and ISO forms read, blank ones refused")
check(N("GMT20241030-010200_Recording", ZONE)["t"] == dt.datetime(2024, 10, 29, 18, 2) and N("room_20170526-020419Z_S1R1", ZONE)["t"] == dt.datetime(2017, 5, 25, 19, 4, 19)
      and N("2025-11-15 15-10-01", ZONE)["t"] == dt.datetime(2025, 11, 15, 15, 10, 1) and N("160503_0001_TR1", ZONE)["day"] == dt.date(2016, 5, 3)
      and N("00019", ZONE) is None,
      "times in file names: UTC and local forms, a recorder's date, none in a bare number")
tests, said = evfolder.folder_dates("23-03-23")
t2, _ = evfolder.folder_dates("meet-2024-10")
check(said == "23-03-23" and any(t(dt.date(2023, 3, 23)) for t in tests) and not any(t(dt.date(2023, 4, 23)) for t in tests)
      and any(t(dt.date(2024, 10, 31)) for t in t2) and not any(t(dt.date(2024, 9, 28)) for t in t2) and evfolder.folder_dates("Banquet")[0] == [],
      "dates in folder names: a day, a month, none")
check(evfolder.next_name("00012", "00013") and not evfolder.next_name("00019", "00021") and evfolder.next_name("a_0009S12", "a_0010S12")
      and evfolder.track_tags("a_0003S12", "a_0003S34") == ("12", "34") and evfolder.track_tags("a_0003S12", "b_0003S34") is None
      and evfolder.camcorder_timecode("14:44:09:47") == "14:44:09;07" and evfolder.camcorder_timecode("01:02:03:12") == "01:02:03:12"
      and evfolder.track_tags("a_0003S12", "a_0004S12") is None and not evfolder.next_name("a_0024S3", "a_0024S4"),
      "file names: next in a series, and the track tags of side-by-side files")
s = lambda a, b: (dt.datetime(2024, 1, 1, 0, 0, a), dt.datetime(2024, 1, 1, 0, 0, b))
check(evfolder.most_at_once([s(0, 10), s(10, 20), s(5, 8)]) == 2 and evfolder.most_at_once([s(0, 10), s(10, 20)]) == 1 and evfolder.most_at_once([]) == 0,
      "cameras at once: one ending as the next starts counts as one")
o = evfolder.optics({"ExifIFD:FocalLength": "70.0 mm", "Canon:MinFocalLength": "70 mm", "Canon:MaxFocalLength": "200 mm", "ExifIFD:FNumber": "4.0",
                     "H264:ImageStabilization": "Off", "H264:Gain": "6 dB"})
check(o == {"focal_mm": 70.0, "focal_min_mm": 70.0, "focal_max_mm": 200.0, "aperture": 4.0, "stabilizer": "Off", "gain": "6 dB"}
      and evfolder.optics({"H264:Make": "x", "H264:ApertureSetting": "117.4"}) == {}, "lens settings are taken from the tags that carry them, and left out when there are none")
check(evfolder.event_name(f"{SRC}/Club/old", SRC) == "Club/old" and evfolder.event_name(f"{SRC}/Solo", f"{SRC}/Solo") == "Solo",
      "events are named by their folder below the root")

if bad:
    print(f"{bad} checks failed; the test folder is kept: {D}")
else:
    shutil.rmtree(D)
print(f"{time.time() - t0:.0f} s")
sys.exit(1 if bad else 0)
