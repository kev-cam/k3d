#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evwords - speech to text on this machine, with word times on the event clock.

  evwords.py transcribe AUDIO -o words.json [--hints FILE] [--offset S --rate R | --event EVENT.json]
  evwords.py remake words.json                      captions and cuts again, without transcribing
  evwords.py compare A.json B.json [-o diff.json]   where two transcripts of one talk differ
  evwords.py place words.json PAGES.txt -o pages.json    when each page of text (each slide) was talked about
  evwords.py join PART.json... -o words.json        parts of one long recording become one words file
  evwords.py label words.json SEGMENTS.json         mark who is talking: the speaker or the audience
  evwords.py mend words.json                        do again what cannot be right in a finished file
  evwords.py fetch MODEL                            download a model: the only step that uses the network

Nothing is sent anywhere: the recogniser and its model run on this machine.

"transcribe" writes words.json and, beside it:
    words.srt, words.vtt   captions
    cuts.json              moments where a video cut is safe: pauses, best between sentences
(an output named x.json gives x.srt, x.vtt and x.cuts.json). All times are event time in seconds.

Times.  t_event = rate * t_file + offset, where t_file is the audio file's own timestamp: the model
evsync.py uses. Give --rate and --offset, or --event with a file made by "evsync.py scan" that lists
this audio file. With neither, event time is the file's own time.

words.json has "segments", each with start, end, text, confidence and "words"; each word has word,
start, end and confidence. Confidence runs from 0 to 1; below 0.5 the recogniser was unsure, and
"summary" counts those words. Word times come from the recogniser and are good to about 0.1 s
inside a phrase. Next to a pause they are checked against the sound: a word does not run on into
the quiet after it or start in the quiet before it. What the recogniser made up is left out
and listed under "warnings": segments it gave almost no chance itself, unsure words written
where the sound has no room for them, the second copy of a phrase that was said once, and a phrase
written over and over. "sound_without_words" lists stretches with sound but no words (applause,
talk too faint to make out, or words the recogniser missed).

Captions have at most two lines of 42 letters. They stop at the end of a sentence or a phrase where
that leaves time to read them, stay up for 1.2 s or more where the talk leaves room, and are gone
before the next word is said. A quick talker can still be too quick to read: no words are left out.

cuts.json lists every end of a sentence, and every other pause of 0.4 s or more. "pause" is the
length of quiet measured in the sound itself between the two words (0 when the talk runs straight
on), "t" is the middle of that quiet, and "score" (0 to 1) puts a long pause between sentences first.

--hints FILE is text about the talk that is already on this machine: an abstract, the slide text.
The sentences with the most names, abbreviations and unusual words are shown to the recogniser so
that it can spell them. It may help or not: it mends some terms and spoils others, and on the one
long technical talk where both ways were tried in full the run without hints had more terms right.
"compare" shows what a hint changed. Use text written in sentences, such as an abstract. Slide text
is a poor hint: the recogniser then writes the slide's abbreviation where the speaker said the
words in full.

The recogniser works through the sound in order, 30 s at a time, and is shown its own last text
as it goes; the hint is shown at the start, and the text carries its spellings on. Shown its own
text, it can fall into writing without full stops and capitals and stay there for minutes: such
a stretch (40 words with no end of a sentence) is done again, shown the last text that had
sentences, and "warnings" says where. The same is done where it wrote one phrase over and over
while other speech went by, or wrote words that the sound has no time for ("mend" does this for a
finished file, and needs the sound and the recogniser for it). --batch N instead cuts the sound at
pauses and recognises N clips at once, each shown the hint: two to three times faster on a GPU,
with more wrong and missing words on a hard recording.

A long recording can be done in parts, so that no one job holds the GPU for long:
    evwords.py transcribe AUDIO --end 1500 -o part1.json
    evwords.py transcribe AUDIO --after part1.json --end 3000 -o part2.json
    evwords.py transcribe AUDIO --after part2.json -o part3.json
    evwords.py join part1.json part2.json part3.json -o words.json
--after starts the next part at the last good pause between sentences of the part before (5 s or
more before its end, so that words cut off by --end are done again) and shows the recogniser what
was said up to there. --start and --end are seconds into the file.

"place" takes a transcript and the text of the slides (for a deck with real text:
pdftotext deck.pdf pages.txt) and finds when each page was talked about, from the words the two
share. It is a second opinion on slide times that uses no video.

"label" takes the stretches that evmix.py writes (segments.json: when the speaker talks, when
someone in the audience does) and gives every word "who". The words file then also lists the
"turns", captions mark a change of talker ([Audience], [Speaker]), and cuts.json marks each
change with "turn". A change of talker is put between two sentences where there is one within 1.5 s;
a short answer inside a question stays with the question. How good this is depends on those stretches; evwords does not listen for it.
If every word falls to one talker, nothing is marked (exit status 1).

"compare" lines up two transcripts of one talk, for example from before and after the sound was
processed, and lists the places where the words differ, so that processing cannot quietly change
what was said. Case, punctuation and spacing are ignored. Each place is marked "sure" when the
recogniser was confident on both sides (listen to these) or "unsure" (more likely its own slip).
Exit status: 0 the same words, 1 differences found, 2 error.

Needs ffmpeg/ffprobe, numpy, scipy. "transcribe" also needs faster-whisper and a model:
    pip install faster-whisper        (for an NVIDIA GPU also: nvidia-cublas-cu12 nvidia-cudnn-cu12)
    evwords.py fetch large-v3
If faster-whisper is in another Python, name that Python in EVWORDS_PYTHON, or as "python" in
~/.config/evwords.json, and evwords carries on in it. Models are kept in EVWORDS_MODELS, else
"models" in the same file, else ~/.local/share/evwords/models, one folder per model.
"""
import argparse, bisect, difflib, importlib.util, json, math, os, re, subprocess, sys, time
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")     # waiting threads sleep instead of spinning: on a machine
os.environ.setdefault("KMP_BLOCKTIME", "0")             # busy with other work, spinning made a CPU run 20 times slower
import numpy as np

SR = 16000          # sample rate the recogniser works at
HOP = 160           # loudness is measured every 10 ms
LOW = 0.5           # below this confidence a word counts as unsure
MIN_PAUSE = 0.15    # shorter quiet than this is part of speaking, not a pause
LINE = 42           # caption line length; a caption has at most two lines
SMALL = set("a an the of to in on at for from with by and or but that is are was were be as if so i we you they he she it this "
            "my your our its their very not no do does can will would could should has have had what which who how when "
            "where than then into about".split())       # a line or a caption should not stop after one of these
ABBREV = {"dr.", "mr.", "mrs.", "ms.", "prof.", "vs.", "e.g.", "i.e.", "fig.", "st.", "jr."}


def die(msg):
    print("evwords: " + msg, file=sys.stderr)
    sys.exit(2)


def note(msg):
    print("evwords: " + msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- where the recogniser lives

def config():
    try:
        with open(os.path.expanduser("~/.config/evwords.json")) as f:
            c = json.load(f)
    except (OSError, ValueError):
        c = {}
    return {"python": os.environ.get("EVWORDS_PYTHON") or c.get("python"),
            "models": os.environ.get("EVWORDS_MODELS") or c.get("models")
                      or os.path.expanduser("~/.local/share/evwords/models")}


def model_path(name):
    """Folder of an installed model (it holds model.bin), or None. A folder path is used as it is."""
    for p in (name, os.path.join(config()["models"], name)):
        if os.path.isfile(os.path.join(p, "model.bin")):
            return p
    return None


def engine_python():
    """The Python that has the recogniser: this one, the configured one, or None."""
    if importlib.util.find_spec("faster_whisper"):
        return sys.executable
    py = config()["python"]
    if py and os.path.isfile(py) and subprocess.run(
            [py, "-c", "import faster_whisper"], capture_output=True).returncode == 0:
        return py
    return None


def need_engine():
    """Carry on in the Python that has the recogniser, or stop with how to install it."""
    py = engine_python()
    if py == sys.executable:
        return
    if py and not os.environ.get("EVWORDS_MOVED"):
        os.environ["EVWORDS_MOVED"] = "1"
        os.execv(py, [py, os.path.abspath(__file__)] + sys.argv[1:])
    die("faster-whisper is not installed in this Python (pip install faster-whisper), and no other "
        "Python is named in EVWORDS_PYTHON or ~/.config/evwords.json")


def preload_gpu_libraries():
    """The engine opens cuBLAS and cuDNN by name when it first needs them. Installed with pip they
    are not on the loader's path, so open them here first; the engine then finds them loaded."""
    import ctypes, glob, site
    for _ in range(2):                    # twice: some need another to be loaded first
        for sp in site.getsitepackages():
            for sub in ("cublas", "cuda_nvrtc", "cudnn"):
                for so in sorted(glob.glob(os.path.join(sp, "nvidia", sub, "lib", "*.so*"))):
                    try:
                        ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass


def load_model(name, device, threads):
    """Returns (model, description). device: auto, cuda or cpu."""
    import ctranslate2, faster_whisper
    path = model_path(name)
    if not path:
        die(f"model '{name}' is not installed in {config()['models']}: run  evwords.py fetch {name}")
    want = device
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
    model = None
    if device == "cuda":
        preload_gpu_libraries()
        try:
            kinds = ctranslate2.get_supported_compute_types("cuda")
            kind = "float16" if "float16" in kinds else "float32"
            model = faster_whisper.WhisperModel(path, device="cuda", compute_type=kind)
            list(model.transcribe(np.zeros(SR, np.float32), language="en", vad_filter=False)[0])   # fails here if a GPU library is missing
        except Exception as e:
            if "model.bin" in str(e):
                die(f"the model could not be read, try again: {e}")
            if want == "cuda":
                die(f"the GPU cannot be used: {e}")
            note(f"the GPU cannot be used ({e}); using the CPU")
            model, device = None, "cpu"
    if model is None:
        kind = "int8"
        model = faster_whisper.WhisperModel(path, device="cpu", compute_type=kind, cpu_threads=threads)
    return model, {"name": "faster-whisper", "version": faster_whisper.__version__,
                   "ctranslate2": ctranslate2.__version__, "model": os.path.basename(os.path.normpath(path)),
                   "device": device, "compute_type": kind}


# ---------------------------------------------------------------- sound

def audio_start(path):
    """The first audio stream's own starting timestamp (0 where the file does not say)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                        "stream=start_time", "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        return float(r.stdout.strip().split(",")[0])
    except ValueError:
        return 0.0


def load_audio(path, channel=None):
    """First audio stream as mono float32 at SR. Sample 0 is the stream's first timestamp; gaps
    inside the stream are kept as silence. channel: None mixes all channels, a number picks one."""
    if not os.path.isfile(path):
        die(f"no such file: {path}")
    af = "aresample=async=1" + (f",pan=mono|c0=c{channel}" if channel is not None else "")
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-af", af,
                        "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    if r.returncode or not r.stdout:
        die(f"cannot read audio from {path}: {r.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(r.stdout, np.float32)


def loudness(x):
    """Level of the speech band in dB, every 10 ms."""
    from scipy.signal import butter, sosfilt
    sos = butter(4, [150, 7000], "bandpass", fs=SR, output="sos")
    zi, out, step = np.zeros((sos.shape[0], 2)), [], HOP * 6000        # a minute at a time
    for i in range(0, len(x) - len(x) % HOP, step):
        y, zi = sosfilt(sos, x[i:i + step].astype(np.float64), zi=zi)
        n = len(y) // HOP
        out.append((y[:n * HOP].reshape(n, HOP) ** 2).mean(1))
    p = np.concatenate(out) if out else np.zeros(0)
    return 10 * np.log10(np.convolve(p, np.ones(3) / 3, "same") + 1e-12)


def quiet(db):
    """For each 10 ms: is it quiet, judged against the speech and the room noise within 10 s?"""
    block, n = 100, len(db)
    nb = max(1, math.ceil(n / block))
    lo, hi = np.empty(nb), np.empty(nb)
    for k in range(nb):
        lo[k], hi[k] = np.percentile(db[max(0, (k - 10) * block):(k + 11) * block], [10, 95])
    mid = (np.arange(nb) + 0.5) * block
    lo, hi = np.interp(np.arange(n), mid, lo), np.interp(np.arange(n), mid, hi)
    return db < lo + np.maximum(6.0, 0.35 * (hi - lo))


def runs_of(flag):
    """Stretches where flag is true, as rows (start, end) in seconds."""
    d = np.diff(np.concatenate([[0], flag.astype(np.int8), [0]]))
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)], 1) * (HOP / SR)


def listen(x):
    """(pauses, q): the quiet stretches of MIN_PAUSE or longer as rows (start, end) in seconds from
    sample 0, and for every 10 ms whether it is quiet."""
    if len(x) < SR:
        return np.zeros((0, 2)), np.zeros(len(x) // HOP, bool)
    q = quiet(loudness(x))
    r = runs_of(q)
    return r[r[:, 1] - r[:, 0] >= MIN_PAUSE], q


def place_pauses(words, pauses):
    """Which gap between two words does each pause belong to? Returns {i: (start, end)}, the pause
    after word i; the longest one where several fall in the same gap. i = -1 is before the first word.
    The recogniser may write words right over a pause. One that sticks out of it is said on that side.
    Of those that lie in it the pause goes after the first that ends a sentence, or else a phrase, or
    else before them all, because the recogniser mostly starts the words after a pause too early."""
    starts, out = [w["start"] for w in words], {}
    for p0, p1 in pauses:
        early = lambda k: p0 - words[k]["start"]
        late = lambda k: words[k]["end"] - p1
        last = bisect.bisect_left(starts, p1 - 0.02) - 1                     # the last word that starts before the end of the pause
        k = last
        while k >= 0 and words[k]["end"] > p0 + 0.02 and not (early(k) >= 0.05 and early(k) >= late(k)):
            k -= 1                                                          # k ends up as the last word that is surely before it
        best, rank = k, -1
        for i in range(k, last + 1):
            if i > k and late(i) >= 0.05:
                break
            r = 0 if i < 0 else 2 if ends_sentence(words[i]["word"]) else words[i]["word"].rstrip("\"'”’)]")[-1:] in tuple(",;:")
            if r > rank:
                best, rank = i, r
        if best not in out or p1 - p0 > out[best][1] - out[best][0]:
            out[best] = (float(p0), float(p1))
    return out


def settle(words, pauses):
    """Make the word times agree with the sound next to a pause: a word does not run on into the
    quiet after it or start in the quiet before it. A time within 0.2 s of the pause's edge is moved
    to the edge. Words written wholly in the quiet are moved to their side of it, where they share the
    time with the words they run into. A word of more than 2 s was stretched over other sound (a laugh,
    chairs, music): the last word of a sentence keeps its start, any other its end. Returns how many
    words were moved."""
    moved, n = set(), len(words)

    def lay(a, b, t0, t1):                                # words a..b said from t0 to t1, in proportion to their length
        share = np.cumsum([0] + [1 + len(w["word"]) for w in words[a:b + 1]])
        for k in range(a, b + 1):
            words[k]["start"], words[k]["end"] = (float(t0 + (t1 - t0) * share[k - a + d] / share[-1]) for d in (0, 1))
            moved.add(k)
    for i, (p0, p1) in place_pauses(words, pauses).items():
        if i >= 0:
            a = words[i]
            if p0 > a["start"] + 0.05:
                if (a["end"] > p0 or p0 - a["end"] <= 0.2) and a["end"] != p0:
                    a["end"] = p0
                    moved.add(i)
            else:
                m, t0 = i, min(a["start"], p0 - 0.1)
                while m > 0 and (words[m]["start"] > p0 - 0.1 * (i - m + 1) or words[m - 1]["end"] > t0 + 1e-6):
                    m -= 1
                    t0 = min(words[m]["start"], p0 - 0.1 * (i - m + 1))
                lay(m, i, t0, p0)
        if i + 1 < n:
            b = words[i + 1]
            if p1 < b["end"] - 0.05:
                if (b["start"] < p1 or b["start"] - p1 <= 0.2) and b["start"] != p1:
                    b["start"] = p1
                    moved.add(i + 1)
            elif b["start"] < p1:
                m, t1 = i + 1, max(b["end"], p1 + 0.1)
                while m + 1 < n and (words[m]["end"] < p1 + 0.1 * (m - i) or words[m + 1]["start"] < t1 - 1e-6):
                    m += 1
                    t1 = max(words[m]["end"], p1 + 0.1 * (m - i))
                lay(i + 1, m, p1, t1)
    for k, w in enumerate(words):
        if w["end"] - w["start"] > 2.0:
            most = 0.4 + 0.08 * len(w["word"])
            if ends_sentence(w["word"]):
                w["end"] = w["start"] + most
            else:
                w["start"] = w["end"] - most
            moved.add(k)
    return len(moved)


def unworded(words, q):
    """Stretches of 1.5 s or more that have sound but no words, as rows (start, end) from sample 0."""
    cover = np.zeros(len(q), bool)
    for w in words:
        cover[max(0, int((w["start"] - 0.3) * SR / HOP)):int((w["end"] + 0.3) * SR / HOP) + 1] = True
    c, k = ~q & ~cover, 31
    c = np.convolve(np.convolve(c, np.ones(k), "same") > 0.5, np.ones(k), "same") > k - 0.5     # join what is under 0.3 s apart
    out = []
    for t0, t1 in runs_of(c):
        i0, i1 = int(t0 * SR / HOP), int(t1 * SR / HOP)
        if t1 - t0 >= 1.5 and (~q[i0:i1]).mean() >= 0.5:
            out.append((float(t0), float(t1)))
    return out


# ---------------------------------------------------------------- hints

TERM = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9'’\-]*[A-Za-z0-9])?")
DOT = "\u2024"      # stands in for the full stop of "Dr." while the text is split into sentences


def hint_parts(text):
    """The hint text as sentences or lines, without what is not said aloud: bullet marks, lines
    repeated on every page (three times or more) and references ("et al")."""
    text = re.sub(r"\b(Dr|Mr|Mrs|Ms|Prof|Fig|St|Jr|vs)\.", r"\1" + DOT, text)
    parts = [s.strip(" \t•➢▪◦*·–-") for s in re.split(r"(?<=[.!?])\s+|\n+", text)]
    return [s for s in parts if s and parts.count(s) < 3 and not re.search(r"\bet\.? al\b", s)]


def terms_in(sentence, pieces):
    """The names (rank 2), abbreviations (3) and unusual words (1) of one sentence, as (rank, word).
    pieces(word) is the number of tokens the recogniser needs to write the word: a word it has to
    spell out in several pieces is one it may get wrong."""
    out = []
    for k, m in enumerate(TERM.finditer(re.sub(r"\S*(://|@|www\.)\S*", " ", sentence))):    # no web or mail addresses
        w = re.sub(r"['’]s$", "", m.group(0))
        if len(w) < 2 or not re.search(r"[A-Za-z]", w):
            continue
        if re.search(r"\d", w) or re.search(r"[A-Z]", w[1:]):
            out.append((3, w))                             # H2O, RS-232, MOSFET, kHz
        elif w[0].isupper() and k > 0:
            out.append((2, w))                             # a name (the first word of a sentence may be any word)
        else:
            n = pieces(w.lower())
            if n >= 3 or (n == 2 and len(w) >= 6):
                out.append((1, w))                         # an unusual word
    return out


def glossary(text, pieces=None):
    """Every name, abbreviation and unusual word of the hint text, once, in the order they appear."""
    pieces = pieces or (lambda w: 1 + len(w) // 5)
    seen = {}
    for s in hint_parts(text):
        for _, w in terms_in(s, pieces):
            seen.setdefault(w.lower(), w)
    return list(seen.values())


def hint_sentences(text, pieces=None, count=None, budget=200):
    """Whole sentences of the hint text, chosen to carry as many of its names, abbreviations and
    unusual words as fit in a budget of recogniser tokens, in their own order. Sentences and not a
    list of terms: the recogniser copies the style of what it is shown, and after a list it stops
    writing full stops. count(text) is the number of tokens in a text."""
    pieces = pieces or (lambda w: 1 + len(w) // 5)
    count = count or (lambda s: 1 + len(s) // 4)
    parts = [s for s in hint_parts(text) if len(s.split()) >= 3]
    found = [terms_in(s, pieces) for s in parts]
    often = {}
    for r, w in (t for f in found for t in f):
        often[w.lower()] = often.get(w.lower(), 0) + 1
    # a name counts double, and a term the text keeps coming back to counts for more
    info = [({w.lower(): (2 if r == 2 else 1) + 0.5 * min(often[w.lower()] - 1, 4) for r, w in f}, count(s) + 1)
            for f, s in zip(found, parts)]
    chosen, have, used = [], set(), 0
    while True:
        best = None
        for k, (terms, cost) in enumerate(info):
            gain = sum(v for t, v in terms.items() if t not in have)
            if k not in chosen and gain and used + cost <= budget and (best is None or gain / cost > best[0]):
                best = (gain / cost, k)
        if best is None:
            break
        chosen.append(best[1])
        have |= set(info[best[1]][0])
        used += info[best[1]][1]
    out = [parts[k].replace(DOT, ".") for k in sorted(chosen)]
    return " ".join(s if s[-1] in ".!?" else s + "." for s in out)


# ---------------------------------------------------------------- transcribe

def event_clock(path, audio):
    """rate and offset for this audio file from a timeline written by evsync.py scan."""
    with open(path) as f:
        ev = json.load(f)
    files = [c for c in ev.get("cameras", []) if isinstance(c, dict) and c.get("file")]
    hit = [c for c in files if os.path.abspath(c["file"]) == os.path.abspath(audio)] or \
          [c for c in files if os.path.basename(c["file"]) == os.path.basename(audio)]
    if len(hit) != 1:
        die(f"{path} lists {os.path.basename(audio)} {len(hit)} times; give --rate and --offset instead")
    clock = hit[0].get("in_recording") or hit[0].get("sync") or {}
    if "rate" not in clock or "offset" not in clock:
        die(f"{path} has no sync for {os.path.basename(audio)}")
    return float(clock["rate"]), float(clock["offset"])


def speech_clips(piece, threshold):
    """Cut the sound at pauses into clips of up to 30 s that hold speech: [start, end] in samples.
    Speech that is less than 5 s apart stays in one clip while the clip is under 30 s."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    clips = []
    for s in get_speech_timestamps(piece, VadOptions(threshold=threshold, min_silence_duration_ms=300,
                                                     max_speech_duration_s=29.0)):
        if clips and s["end"] - clips[-1][0] <= 29.5 * SR and s["start"] - clips[-1][1] <= 5 * SR:
            clips[-1][1] = s["end"]
        else:
            clips.append([s["start"], s["end"]])
    return clips


def collect(it, shift, tell=None):
    """Segments from the recogniser's stream, with times moved on by shift seconds."""
    segs = []
    for s in it:
        words = []
        for w in s.words or []:
            new = {"word": w.word.strip(), "start": w.start + shift, "end": w.end + shift, "confidence": float(w.probability)}
            if words and re.match(r"[-./&:,%]", w.word) and words[-1]["word"][-1:].isalnum():
                join_words(words[-1], new)                      # no space before it: the rest of the word before
            elif new["word"]:
                words.append(new)
        if words:
            segs.append({"start": words[0]["start"], "end": words[-1]["end"], "text": s.text.strip(),
                         "confidence": float(math.exp(min(0.0, s.avg_logprob))),
                         "no_speech": float(s.no_speech_prob), "compression": float(s.compression_ratio),
                         "words": words})
        if tell:
            tell(s.end)
    return segs


def join_words(a, b):
    """Word b is the rest of word a."""
    a.update(word=a["word"] + b["word"], end=max(a["end"], b["end"]), confidence=min(a["confidence"], b["confidence"]))


def belongs(a, b):
    """Is the written word b the rest of word a? The recogniser breaks words at punctuation: "wide" "-band",
    "1" ".2", "10" ",000", "U" ".S."."""
    if not re.match(r"[-./&:,][^\W_]", b) or not a[-1:].isalnum():
        return False
    if b[1].isdigit() and not a[-1].isdigit():
        return b[0] == "-" and bool(re.fullmatch(r"\W*[A-Z]{1,5}", a))       # "RS" "-232", but not "to" "-40"
    return b[0] != "," or b[1].isdigit()


def glue(segs):
    """Put words that were broken at punctuation together again."""
    for s in segs:
        out = []
        for w in s["words"]:
            if out and belongs(out[-1]["word"], w["word"]):
                join_words(out[-1], w)
            else:
                out.append(w)
        if len(out) < len(s["words"]):
            s["words"], s["text"] = out, " ".join(w["word"] for w in out)


def flat_runs(words, least=40):
    """Where the recogniser stopped writing sentences: index ranges (i0, i1) of 'least' or more
    words in a row with no end of a sentence and next to no commas (a long real sentence has
    commas: under one comma in 50 words is not a sentence)."""
    out, i0 = [], 0
    for i, w in enumerate(words):
        if ends_sentence(w["word"]) or i == len(words) - 1:
            commas = sum(v["word"].rstrip("\"'”’)]")[-1:] in ",;:" for v in words[i0:i + 1])
            if i + 1 - i0 >= least and commas * 50 <= i + 1 - i0:
                out.append((i0, i + 1))
            i0 = i + 1
    return out


def crammed(words):
    """Index ranges of words the sound has no time for: four or more in under 0.06 s each."""
    flag = np.zeros(len(words) + 1, bool)
    for i in range(len(words) - 3):
        if words[i + 3]["end"] - words[i]["start"] < 0.24:
            flag[i:i + 4] = True
    edge = np.flatnonzero(np.diff(np.concatenate([[False], flag]).astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edge[::2], edge[1::2])]


def repeats(words):
    """Where the recogniser wrote one phrase over and over: [(i0, i1, n)], a phrase of n words (three or
    more) three or more times running."""
    t, out, i = ["".join(plain(w["word"])) for w in words], [], 0
    while i < len(t):
        long, of = 0, 0
        for n in range(3, 16):
            r = 1
            while i + (r + 1) * n <= len(t) and t[i + r * n:i + (r + 1) * n] == t[i:i + n]:
                r += 1
            if r >= 3 and r * n > long:
                long, of = r * n, n
        if long:
            out.append((i, i + long, of))
        i += long or 1
    return out


def impossible(words):
    """One flag per word: it cannot have been said as it is written, because the sound has no time for it or
    because it is the second or later copy of a phrase written over and over."""
    flag = np.zeros(len(words), bool)
    for i0, i1 in crammed(words):
        flag[i0:i1] = True
    for i0, i1, n in repeats(words):
        flag[i0 + n:i1] = True
    return flag


def weak_runs(words):
    """Stretches worth doing again: [(i0, i1, kind)] in order, kind "flat" (no sentences, see flat_runs) or
    "impossible". The second kind is widened to a pause or the end of a sentence 4 s or more away on both
    sides (15 s at most), because the word times around it are wrong too."""
    out = [(i0, i1, "flat") for i0, i1 in flat_runs(words)]
    flag = impossible(words)
    rest = lambda i: i <= 0 or i >= len(words) or ends_sentence(words[i - 1]["word"]) or words[i]["start"] - words[i - 1]["end"] >= 0.3
    i = 0
    while i < len(words):
        if not flag[i]:
            i += 1
            continue
        a = b = i
        while b < len(words) and flag[b]:
            b += 1
        t0, t1 = words[a]["start"], words[b - 1]["end"]
        while a > 0 and not (t0 - words[a]["start"] >= 4 and rest(a)) and t0 - words[a - 1]["start"] < 15:
            a -= 1
        while b < len(words) and not (words[b]["start"] - t1 >= 4 and rest(b)) and words[b]["end"] - t1 < 15:
            b += 1
        i = b
        if out and out[-1][2] == "impossible" and out[-1][1] >= a:
            out[-1] = (out[-1][0], b, "impossible")
        else:
            out.append((a, b, "impossible"))
    flats = [r for r in out if r[2] == "flat"]
    return sorted(flats + [r for r in out if r[2] != "flat" and all(r[1] <= f[0] or r[0] >= f[1] for f in flats)])


def mend(segs, piece, shift, again, hint="", kinds=("flat", "impossible")):
    """The recogniser is shown its own last text, so once it goes wrong it can stay wrong for a while: it
    writes without full stops and capitals, or writes one phrase over and over while real speech goes by.
    It also writes words that the sound has no time for. Each such stretch is done again on its own:
    again(sound, shown, context) returns new segments with times from the start of that sound. A stretch
    without sentences is shown the last text that did have them, and the new words are kept if they have
    sentences and are not many fewer. Otherwise the new words are kept if fewer of them are impossible and
    no more is lost than that. segs is changed in place; times in it run from 'shift' at the start of piece.
    Returns notes for the warnings."""
    notes = []
    words = [w for s in segs for w in s["words"]]
    for i0, i1, kind in reversed(weak_runs(words)):
        if kind not in kinds:
            continue
        old = words[i0:i1]
        t0 = (words[i0 - 1]["end"] + old[0]["start"]) / 2 if i0 else shift
        t1 = (old[-1]["end"] + words[i1]["start"]) / 2 if i1 < len(words) else shift + len(piece) / SR
        shown = " ".join(w["word"] for w in words[max(0, i0 - 60):i0]) or hint
        sound = piece[max(0, int((t0 - shift) * SR)):int((t1 - shift) * SR)]
        wrong = (lambda ws: sum(b - a for a, b in flat_runs(ws))) if kind == "flat" else (lambda ws: int(impossible(ws).sum()))
        sound_words = lambda ws: sum(w["confidence"] for w, bad in zip(ws, impossible(ws)) if not bad)
        stops = lambda ws: sum(ends_sentence(w["word"]) for w, bad in zip(ws, impossible(ws)) if not bad)
        first = left = wrong(old)
        best = None
        for context in (True, False) if kind == "flat" else (False, True):
            new = again(sound, shown, context)
            nw = [w for s in new for w in s["words"]]
            if kind == "flat":
                ok = len(nw) >= 0.8 * len(old) and wrong(nw) <= 0.5 * len(old)
            else:
                ok = sound_words(nw) >= 0.95 * sound_words(old) and stops(nw) >= 0.5 * stops(old)
            if ok and wrong(nw) < left:
                best, left = new, wrong(nw)
            if best is not None and left == 0:
                break
        what = "written without sentences" if kind == "flat" else "that cannot have been said as written (repeated, or no time for them)"
        bad = old if kind == "flat" else [w for w, x in zip(old, impossible(old)) if x]
        note_ = {"at": t0, "text": " ".join(w["word"] for w in bad[:10])}
        if best is None:
            notes.append(dict(note_, what=f"{first} words {what}; doing them again did not help"))
            continue
        keep = []
        for s in segs:
            for part in ([w for w in s["words"] if w["start"] < t0], [w for w in s["words"] if w["start"] >= t1]):
                if part:
                    keep.append(s if len(part) == len(s["words"]) else
                                dict(s, words=part, text=" ".join(w["word"] for w in part),
                                     start=part[0]["start"], end=part[-1]["end"]))
        same = lambda a, b: plain(a["word"]) == plain(b["word"])
        if i0 and same(words[i0 - 1], best[0]["words"][0]):             # no word twice where old and new meet
            del best[0]["words"][0]
        if i1 < len(words) and best[-1]["words"] and same(words[i1], best[-1]["words"][-1]):
            del best[-1]["words"][-1]
        best = [s for s in best if s["words"]]
        for s in best:
            for w in s["words"]:
                w["start"], w["end"] = w["start"] + t0, w["end"] + t0
            s.update(start=s["words"][0]["start"], end=s["words"][-1]["end"], text=" ".join(w["word"] for w in s["words"]))
        segs[:] = sorted(keep + best, key=lambda s: s["start"])
        notes.append(dict(note_, what=f"{first} words {what}; done again" + (f", {left} still so" if left else "")))
    return notes[::-1]


def recognise(x, a, hint, model, before=""):
    """Segments with times in seconds from sample 0 of x. Returns (segments, language, seconds
    taken, seconds of sound, seconds of speech, notes).
    Two ways of working. In order (the default): 30 s windows one after the other, each shown the
    text of the window before it; the first is shown the hint and 'before', the text that came
    before this part. In clips (--batch N): the sound is cut at pauses into clips of up to 30 s
    that are recognised on their own, N at a time, each shown only the hint. Faster, less exact."""
    i0 = int(round((a.start or 0) * SR))
    i1 = int(round(a.end * SR)) if a.end else len(x)
    piece = x[i0:i1]
    opts = dict(language=None if a.language == "auto" else a.language, beam_size=a.beam, word_timestamps=True)
    t0, total, language, notes = time.time(), len(piece) / SR, a.language, []
    clips = speech_clips(piece, a.vad_threshold) if a.batch > 0 else []
    speech = sum(c1 - c0 for c0, c1 in clips) / SR if a.batch > 0 else None
    last = [time.time()]

    def tell(done):
        if time.time() - last[0] > 30:
            last[0] = time.time()
            note(f"{done / 60:.1f} of {total / 60:.1f} min, {done / (last[0] - t0):.1f} times real time")

    def in_order(sound, shown, context, tell=None):
        it, info = model.transcribe(
            sound, condition_on_previous_text=context, vad_filter=not a.no_vad, initial_prompt=shown or None,
            vad_parameters={"threshold": a.vad_threshold, "min_silence_duration_ms": 1000}, **opts)
        return collect(it, 0.0, tell), info

    while True:
        try:
            if a.batch > 0:
                from faster_whisper import BatchedInferencePipeline
                it, info = BatchedInferencePipeline(model).transcribe(
                    piece, clip_timestamps=[{"start": c0 / SR, "end": c1 / SR} for c0, c1 in clips],
                    batch_size=a.batch, without_timestamps=False, hotwords=hint or None, **opts) if clips else ([], None)
                segs = collect(it, 0.0, tell)
            else:
                segs, info = in_order(piece, (hint + " " + before).strip(), not a.no_context, tell)
                speech = getattr(info, "duration_after_vad", None)
                if not a.no_context:
                    notes = mend(segs, piece, 0.0, lambda sound, shown, context: in_order(sound, shown, context)[0], hint)
                    for n in notes:
                        note(f"at {n['at'] / 60:.1f} min: {n['what']}")
            language = info.language if info else language
            break
        except RuntimeError as e:
            if "out of memory" not in str(e) or a.batch < 2:
                raise
            a.batch //= 2                   # the clips did not fit in the GPU's memory together
            note(f"not enough GPU memory: starting again with --batch {a.batch}")
    for s in segs:                          # times from sample 0 of x
        for w in s["words"]:
            w["start"], w["end"] = w["start"] + i0 / SR, w["end"] + i0 / SR
        s["start"], s["end"] = s["start"] + i0 / SR, s["end"] + i0 / SR
    for n in notes:
        n["at"] += i0 / SR
    segs.sort(key=lambda s: s["start"])
    return segs, language, time.time() - t0, total, speech if speech is not None else total, notes


def tidy(segs):
    """Word times never run backwards; number the segments; list what looks wrong."""
    warnings, t, run = [], -1e9, 1
    for n, s in enumerate(segs):
        for w in s["words"]:
            w["start"] = max(w["start"], t)
            w["end"] = max(w["end"], w["start"])
            t = w["start"]
        s["id"] = n
        s["start"], s["end"] = s["words"][0]["start"], max(w["end"] for w in s["words"])
        run = run + 1 if n and s["text"].lower() == segs[n - 1]["text"].lower() else 1
        if run == 3:
            warnings.append({"at": s["start"], "what": "the same words three times running: "
                             "the recogniser may be looping", "text": s["text"][:80]})
        if s["compression"] > 2.4:
            warnings.append({"at": s["start"], "what": "very repetitive text", "text": s["text"][:80]})
    return warnings


def weed(segs):
    """Take out what is not speech: "words" with no letter or digit in them, and segments the
    recogniser made up. Made up means: it gave the segment almost no chance itself (an echo of
    the hint looks like this), or it wrote four or more unsure words where the sound leaves no
    time to say them. Also out: the second copy of a phrase where the sound has no time for it, and
    the copies of a phrase written over and over. Returns what was left out, for the warnings."""
    out, kept = [], []
    for s in segs:
        words = [w for w in s["words"] if re.search(r"\w", w["word"])]
        if not words:
            continue
        if len(words) < len(s["words"]):
            s["words"], s["text"] = words, " ".join(w["word"] for w in words)
            s["start"], s["end"] = words[0]["start"], max(w["end"] for w in words)
        mean = sum(w["confidence"] for w in words) / len(words)
        why = None
        if s["confidence"] < 0.2 and mean < 0.3:
            why = "left out: the recogniser itself gave these words almost no chance"
        elif len(words) >= 4 and s["end"] - s["start"] < 0.08 * len(words) and mean < LOW:
            why = "left out: unsure words with no time in the sound to say them"
        if why:
            out.append({"at": s["start"], "what": why, "text": s["text"][:120]})
        else:
            kept.append(s)
    # a phrase written twice and said once: the copy that the sound has no time for, or a phrase over and over
    words = [w for s in kept for w in s["words"]]
    t, drop = ["".join(plain(w["word"])) for w in words], {}
    good = list(t)                                          # only what the sound had time for can be the copy that was said
    for i0, i1 in crammed(words):
        good[i0:i1] = [None] * (i1 - i0)
    for i0, i1 in crammed(words):
        for j0, j1 in ((max(0, i0 - 60), i0), (i1, i1 + 60)):
            m = difflib.SequenceMatcher(None, t[i0:i1], good[j0:j1], autojunk=False).find_longest_match(0, i1 - i0, 0, len(good[j0:j1]))
            sure = sum(w["confidence"] for w in words[i0:i1]) >= LOW * (i1 - i0)
            if m.size >= max(4, 0.6 * (i1 - i0)) and not (sure and words[i1 - 1]["end"] - words[i0]["start"] > 0.025 * (i1 - i0)):
                copy = range(i0 + m.a, i0 + m.a + m.size)
                drop.update({i: "left out: written a second time, with no time in the sound to say it"
                             for i in range(i0, i1) if i in copy or words[i]["confidence"] < LOW})
                break
    for i0, i1, n in repeats(words):
        ws = words[i0 + n:i1]
        if sum(w["confidence"] for w in ws) < LOW * len(ws) or any(a < i1 and b > i0 + n for a, b in crammed(words)):
            drop.update({i: "left out: one phrase written over and over" for i in range(i0 + n, i1)})
    i = 0
    while i < len(words):
        j = i
        while drop.get(j) and drop.get(j) == drop.get(i):
            j += 1
        if j > i:
            out.append({"at": words[i]["start"], "what": drop[i], "text": " ".join(w["word"] for w in words[i:j])[:120]})
        i = max(j, i + 1)
    gone = {id(words[i]) for i in drop}
    segs[:] = []
    for s in kept:
        ws = [w for w in s["words"] if id(w) not in gone]
        if ws and len(ws) < len(s["words"]):
            s.update(words=ws, text=" ".join(w["word"] for w in ws), start=ws[0]["start"], end=max(w["end"] for w in ws))
        if ws:
            segs.append(s)
    return out


def all_words(doc):
    return [w for s in doc["segments"] for w in s["words"]]


def start_after(path):
    """Where the part after the part in 'path' should start: at that part's last good pause between
    sentences. Returns (event time of the pause, the text just before it, the part's clock)."""
    d = read_words(path)
    cuts_file = beside(path)[2]
    if os.path.isfile(cuts_file):
        with open(cuts_file, encoding="utf-8") as f:
            cuts = json.load(f)["cuts"]
    else:
        cuts = find_cuts(d)["cuts"]
    end = d["part"][1]
    good = [c for c in cuts if c["pause"] >= 0.4 and c["t"] <= end - 5]
    best = [c for c in good if c["kind"] == "sentence"] or good
    if not best:
        die(f"{path} has no pause to start the next part at")
    t = best[-1]["t"]
    said = [w["word"] for w in all_words(d) if w["start"] < t]
    return t, " ".join(said[-60:]), d["time"]


def polish(segs, x, ev, notes, start, end):
    """The last steps on new segments with times in seconds from sample 0 of x: word times agree with the
    pauses in the sound, what was made up is left out, times become event time. notes: warnings so far.
    Returns (pauses, words moved to a pause edge, warnings, sound without words)."""
    tidy(segs)
    warnings = notes + weed(segs)                 # first, while the word times are still the recogniser's own
    pauses, q = listen(x)
    moved = settle([w for s in segs for w in s["words"]], pauses)
    warnings += tidy(segs)
    words = [w for s in segs for w in s["words"]]
    silent = [[ev(t0), ev(t1)] for t0, t1 in unworded(words, q) if t1 > start and t0 < end]
    for s in segs:
        for w in s["words"]:
            w["start"], w["end"], w["confidence"] = ev(w["start"]), ev(w["end"]), round(w["confidence"], 3)
        s["start"], s["end"] = ev(s["start"]), ev(s["end"])
        for k in ("confidence", "no_speech", "compression"):
            s[k] = round(s[k], 3)
    for w in warnings:
        w["at"] = ev(w["at"])
    return pauses, moved, warnings, silent


def cmd_mend(a):
    """Do again what cannot have been said as written in a finished words file."""
    need_engine()
    doc = read_words(a.words)
    words = all_words(doc)
    runs = [r for r in weak_runs(words) if r[2] == "impossible"]
    audio = a.audio or doc["audio"]
    if not runs:
        print("nothing to mend: no phrase is written over and over, and the sound has time for every word")
        return 0
    x, tm, eng = load_audio(audio, doc["channel"] if isinstance(doc.get("channel"), int) else None), doc["time"], doc["engine"]
    rel = lambda t: (t - tm["offset"]) / tm["rate"] - tm["file_start"]
    ev = lambda t: round(tm["rate"] * (tm["file_start"] + t) + tm["offset"], 3)
    for s in doc["segments"]:
        for o in [s] + s["words"]:
            o["start"], o["end"] = rel(o["start"]), rel(o["end"])
    model, _ = load_model(a.model or eng["model"], a.device, a.threads)
    t0, segs, before = time.time(), doc["segments"], int(impossible(words).sum())

    def again(sound, shown, context):
        it, _ = model.transcribe(sound, condition_on_previous_text=context, vad_filter=eng.get("speech_filter", True),
                                 vad_parameters={"threshold": eng.get("speech_filter_threshold", 0.5), "min_silence_duration_ms": 1000},
                                 initial_prompt=shown if context and shown else None, language=eng.get("language", "en"),
                                 beam_size=eng.get("beam_size", 5), word_timestamps=True)
        return collect(it, 0.0)
    notes = mend(segs, x, 0.0, again, kinds=("impossible",))
    part = [rel(t) for t in doc["part"]]
    pauses, moved, warnings, doc["sound_without_words"] = polish(segs, x, ev, notes, part[0], part[1])
    doc["warnings"] += [w for w in warnings if w not in doc["warnings"]]
    left = int(impossible(all_words(doc)).sum())
    doc["mended"] = {"stretches": len(runs), "impossible_words_before": before, "impossible_words_after": left,
                     "wall_s": round(time.time() - t0, 1)}
    summarise(doc, doc["summary"]["words_moved_to_a_pause_edge"] + moved)
    out = a.output or a.words
    write_words(doc, out)
    write_extras(doc, out, pauses)
    print(f"{len(runs)} stretches done again in {time.time() - t0:.0f} s; words that cannot have been said as written: {before} before, {left} now")
    for w in warnings:
        print(f"   {clock(w['at'])}: {w['what']}: {w['text'][:90]}")
    return 0


def cmd_transcribe(a):
    need_engine()
    if (a.rate is not None or a.offset is not None) + bool(a.event) + bool(a.after) > 1:
        die("give one of: --event, --rate and --offset, --after")
    if a.batch > 0 and a.no_vad:
        die("--no-vad needs --batch 0")
    rate, offset, source = 1.0, 0.0, "the file's own time"
    if a.event:
        rate, offset = event_clock(a.event, a.audio)
        source = os.path.abspath(a.event)
    elif a.rate is not None or a.offset is not None:
        rate, offset, source = a.rate or 1.0, a.offset or 0.0, "--rate and --offset"
    first, before = audio_start(a.audio), ""
    if a.after:
        t, before, clock_ = start_after(a.after)
        rate, offset, source = clock_["rate"], clock_["offset"], clock_["from"]
        a.start = (t - offset) / rate - first
        note(f"starts {a.start:.2f} s into the file, at a pause in {a.after}")
    hints = ""
    for h in a.hints or []:
        try:
            with open(h, encoding="utf-8", errors="replace") as f:
                hints += f.read() + "\n"
        except OSError as e:
            die(f"cannot read hints: {e}")
    x = load_audio(a.audio, a.channel)
    ev = lambda t: round(rate * (first + t) + offset, 3)
    model, engine = load_model(a.model, a.device, a.threads)
    tok = model.hf_tokenizer
    pieces = lambda w: len(tok.encode(" " + w, add_special_tokens=False).ids)
    # room for the hint: what is shown can be 223 tokens, and a later part is also shown the text before it
    room = 120 if before else 200
    hint = hint_sentences(hints, pieces, pieces, room) if hints else ""
    if hint:
        note("shown to the recogniser: " + hint)
    segs, language, wall, total, speech, notes = recognise(x, a, hint, model, before)
    pauses, moved, warnings, silent = polish(segs, x, ev, notes, a.start or 0, a.end or len(x) / SR)
    engine.update({"language": language, "beam_size": a.beam, "batch": a.batch,
                   "speech_filter": a.batch > 0 or not a.no_vad, "speech_filter_threshold": a.vad_threshold,
                   "shown_previous_text": a.batch == 0 and not a.no_context})
    doc = {"version": 1, "tool": "evwords", "audio": os.path.abspath(a.audio),
           "channel": "all mixed" if a.channel is None else a.channel,
           "time": {"model": "t_event = rate * t_file + offset; t_file is the audio file's own timestamp",
                    "rate": rate, "offset": offset, "file_start": first, "from": source},
           "span": [ev(0.0), ev(len(x) / SR)],
           "part": [ev(a.start or 0.0), ev(a.end or len(x) / SR)],
           "engine": engine,
           "hints": {"files": [os.path.abspath(h) for h in a.hints or []], "shown": hint,
                     "terms": glossary(hints, pieces) if hints else []},
           "speed": {"audio_s": round(total, 1), "speech_s": round(speech, 1),
                     "wall_s": round(wall, 1), "audio_min_per_min": round(total / max(wall, 1e-6), 1)},
           "warnings": warnings, "sound_without_words": silent, "segments": segs}
    summarise(doc, moved)
    write_words(doc, a.output)
    write_extras(doc, a.output, pauses)
    report(doc)
    return 0


def summarise(doc, moved):
    words = all_words(doc)
    doc["summary"] = {"segments": len(doc["segments"]), "words": len(words),
                      "unsure_words": sum(w["confidence"] < LOW for w in words), "unsure_below": LOW,
                      "words_moved_to_a_pause_edge": moved,
                      "sound_without_words_s": round(sum(t1 - t0 for t0, t1 in doc["sound_without_words"]), 1)}


def report(doc):
    s, e = doc["summary"], doc["engine"]
    print(f"{s['words']} words in {s['segments']} segments, {s['unsure_words']} unsure (confidence below {LOW}); "
          f"{doc['speed']['audio_s'] / 60:.1f} min of audio in {doc['speed']['wall_s'] / 60:.1f} min "
          f"({doc['speed']['audio_min_per_min']} times real time, {e['model']} on {e['device']})")
    if doc["sound_without_words"]:
        print(f"{len(doc['sound_without_words'])} stretches with sound but no words, {s['sound_without_words_s']} s in all")
    for w in doc["warnings"]:
        print(f"   warning at {clock(w['at'])}: {w['what']}: {w['text']}")


def cmd_join(a):
    """Parts of one recording, made with --end and --after, become one words file. A later part
    wins from where it starts."""
    docs = sorted((read_words(p) for p in a.parts), key=lambda d: d["part"][0])
    one = docs[0]
    same = lambda d: (d["audio"], d.get("channel"), d["time"]["rate"], d["time"]["offset"])
    if any(same(d) != same(one) for d in docs):
        die("the parts are not from the same sound on the same clock")
    out = dict(one, part=[one["part"][0], docs[-1]["part"][1]], joined=[os.path.abspath(p) for p in a.parts],
               segments=[], warnings=[], sound_without_words=[])
    for n, d in enumerate(docs):
        t0 = d["part"][0] if n else -math.inf
        t1 = docs[n + 1]["part"][0] if n + 1 < len(docs) else math.inf
        if t1 > d["part"][1] + 0.01 and t1 < math.inf:
            out["warnings"].append({"at": d["part"][1], "what": "nothing was transcribed from here to the next part",
                                    "text": clock(t1)})
        for s in d["segments"]:
            words = [w for w in s["words"] if t0 <= w["start"] < t1]
            if words:
                text = s["text"] if len(words) == len(s["words"]) else " ".join(w["word"] for w in words)
                out["segments"].append(dict(s, words=words, text=text, start=words[0]["start"],
                                            end=max(w["end"] for w in words), id=len(out["segments"])))
        out["warnings"] += [w for w in d["warnings"] if t0 <= w["at"] < t1 and re.search(r"\w", w["text"])]
        out["sound_without_words"] += [[max(g0, d["part"][0]), min(g1, t1)] for g0, g1 in d["sound_without_words"]
                                       if min(g1, t1) - max(g0, d["part"][0]) >= 1.5]
    out["warnings"] += weed(out["segments"])
    for n, s in enumerate(out["segments"]):
        s["id"] = n
    pauses, q = heard(out)
    if q is not None:                       # sound without words, again for the whole: words may have been left out
        tm = out["time"]
        rel = lambda t: (t - tm["offset"]) / tm["rate"] - tm["file_start"]
        ev = lambda t: round(tm["rate"] * (tm["file_start"] + t) + tm["offset"], 3)
        ww = all_words(out)
        for w in ww:
            w["start"], w["end"] = rel(w["start"]), rel(w["end"])
        settle(ww, pauses)
        out["sound_without_words"] = [[ev(t0), ev(t1)] for t0, t1 in unworded(ww, q)
                                      if t1 > rel(out["part"][0]) and t0 < rel(out["part"][1])]
        for w in ww:
            w["start"], w["end"] = ev(w["start"]), ev(w["end"])
        for s in out["segments"]:
            s["start"], s["end"] = s["words"][0]["start"], max(w["end"] for w in s["words"])
    wall = sum(d["speed"]["wall_s"] for d in docs)
    total = sum(d["speed"]["audio_s"] for d in docs)
    out["speed"] = {"audio_s": round(total, 1), "speech_s": round(sum(d["speed"]["speech_s"] for d in docs), 1),
                    "wall_s": round(wall, 1), "audio_min_per_min": round(total / max(wall, 1e-6), 1)}
    summarise(out, sum(d["summary"]["words_moved_to_a_pause_edge"] for d in docs))
    write_words(out, a.output)
    write_extras(out, a.output, pauses)
    report(out)
    return 0


# ---------------------------------------------------------------- outputs

def write_words(doc, path):
    """JSON with one word per line, so the file can be read and compared by eye."""
    head = json.dumps({k: v for k, v in doc.items() if k != "segments"}, indent=1, ensure_ascii=False)
    segs = []
    for s in doc["segments"]:
        h = json.dumps({k: v for k, v in s.items() if k != "words"}, ensure_ascii=False)
        ws = ",\n    ".join(json.dumps(w, ensure_ascii=False) for w in s["words"])
        segs.append("  " + h[:-1] + ', "words": [\n    ' + ws + "\n  ]}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(head[:head.rindex("}")].rstrip() + ',\n "segments": [\n' + ",\n".join(segs) + "\n ]\n}\n")
    print("wrote", path)


def beside(path):
    """Names of the caption and cut files that go with a words file."""
    stem = path[:-5] if path.lower().endswith(".json") else path
    cuts = stem[:-5] + "cuts.json" if stem.endswith("words") else stem + ".cuts.json"
    return stem + ".srt", stem + ".vtt", cuts


def ends_sentence(word):
    t = word.rstrip("\"'”’)]")
    return (t.endswith((".", "?", "!")) and not t.endswith("..") and t.lower() not in ABBREV
            and not re.fullmatch(r"(?:[A-Za-z]\.)+", t))


def sentences(words):
    """Index ranges (i0, i1) of the sentences in a list of words. A change of talker ends one too."""
    out, i0 = [], 0
    for i, w in enumerate(words):
        if ends_sentence(w["word"]) or i == len(words) - 1 or words[i + 1].get("who") != w.get("who"):
            out.append((i0, i + 1))
            i0 = i + 1
    return out


def fits(text):
    """Can this text be a caption: one line, or two lines of at most LINE letters?"""
    if len(text) <= LINE or " " not in text:
        return True
    k = text.rfind(" ", 0, LINE + 1)
    return k > 0 and len(text) - k - 1 <= LINE


def two_lines(text):
    """The text on one line or two, broken near the middle, after punctuation where there is some, not after
    a small word that belongs to the next one."""
    if len(text) <= LINE:
        return text
    cuts = [i for i, c in enumerate(text) if c == " " and i <= LINE and len(text) - i - 1 <= LINE] or \
           [i for i, c in enumerate(text) if c == " "]
    if not cuts:
        return text
    i = min(cuts, key=lambda i: abs(i - len(text) / 2) - (6 if text[i - 1] in ",;:.?!" else 0)
            + (6 if text[:i].split()[-1].lower() in SMALL else 0))
    return text[:i] + "\n" + text[i + 1:]


def on_screen(text, start, end, nxt):
    """When a caption may leave: at the end of its words, later if it needs longer to be read (17 letters a
    second, 1.2 s at least, up to 1.5 s more), and always before the next word is said."""
    return min(max(end, min(end + 1.5, start + max(1.2, len(text) / 17))), nxt - 0.04)


def caption_cuts(words, mark, nxt):
    """Cut a run of words into captions as a whole: of all the ways to do it, the one that costs least. A caption
    costs something for being there, for leaving too little time to read it, and for stopping inside a
    sentence or a phrase. mark: text in front of the first. nxt: when the next word after these is said.
    Returns [(i0, i1)]."""
    n = len(words)
    size = np.cumsum([0] + [len(w["word"]) + 1 for w in words])
    stop = [ends_sentence(w["word"]) for w in words]
    cost, back = [0.0] + [math.inf] * n, [0] * (n + 1)
    for j in range(1, n + 1):
        b = words[j - 1]
        after = words[j]["start"] if j < n else nxt
        end = 0.0
        if not stop[j - 1] and j < n:
            end = 0.35 if b["word"][-1:] in ",;:" else 1.4 if b["word"].lower() in SMALL else 0.9
            end -= min(0.6, max(0.0, after - b["end"])) * 1.2
        inside = 0.0
        for i in range(j - 1, -1, -1):
            a = words[i]
            letters = size[j] - size[i] - 1 + (len(mark) if i == 0 else 0)
            if i < j - 1:
                gap = a["end"] and words[i + 1]["start"] - a["end"]
                inside += (0.3 if stop[i] else 0.0) + (3 * (gap - 0.8) if gap > 0.8 else 0.0)
                if letters > 2 * LINE + 1 or max(b["end"], a["end"]) - a["start"] > 7.0:
                    break
                if letters > LINE and not fits((mark if i == 0 else "") + " ".join(w["word"] for w in words[i:j])):
                    continue
            shown = on_screen(" " * int(letters), a["start"], max(b["end"], a["end"]), after) - a["start"]
            c = cost[i] + 0.3 + end + inside + 2 * max(0.0, 1.0 - shown) + 1.5 * max(0.0, letters / 20 - shown)
            if c < cost[j]:
                cost[j], back[j] = c, i
    out, j = [], n
    while j:
        out.append((back[j], j))
        j = back[j]
    return out[::-1]


def captions(words):
    """[(start, end, text)]: one or two lines, 7 s at most, cut between sentences and phrases where that leaves
    time to read. Where the words say who is talking (see label), a caption never holds two talkers and
    one at a change of talker starts with [Audience] or [Speaker]."""
    caps, who, i0 = [], None, 0
    for i in range(1, len(words) + 1):
        if i < len(words) and words[i].get("who") == words[i - 1].get("who") and words[i]["start"] - words[i - 1]["end"] < 2.0:
            continue
        run, nxt = words[i0:i], words[i]["start"] if i < len(words) else math.inf
        now = run[0].get("who")
        mark = f"[{now.capitalize()}] " if now and now != who and (who or now != "speaker") else ""
        who = now or who
        for a, b in caption_cuts(run, mark, nxt):
            caps.append([run[a]["start"], max(w["end"] for w in run[a:b]), (mark if a == 0 else "") + " ".join(w["word"] for w in run[a:b])])
        i0 = i
    for k, c in enumerate(caps):
        c[1] = on_screen(c[2], c[0], c[1], caps[k + 1][0] if k + 1 < len(caps) else math.inf)
    for k in range(len(caps) - 1, -1, -1):              # the sound had no time for these words: take it from before them
        if caps[k][1] - caps[k][0] < 0.5:
            room = caps[k - 1][0] + 0.7 if k else 0.0
            caps[k][0] = max(min(caps[k][0], caps[k][1] - 0.5), min(room, caps[k][0]))
            if k and caps[k - 1][1] > caps[k][0] - 0.04:
                caps[k - 1][1] = caps[k][0] - 0.04
    return [c for c in caps if c[1] > 0]


def stamp(t, point):
    ms = int(round(max(t, 0.0) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{point}{ms % 1000:03d}"


def clock(t):
    return ("-" if t < 0 else "") + f"{int(abs(t)) // 3600}:{int(abs(t)) // 60 % 60:02d}:{abs(t) % 60:04.1f}"


def find_cuts(doc, pauses=None):
    """Where a cut is safe. pauses: the quiet stretches of the sound (from listen), in seconds from
    its first sample; without them a pause is the gap between the recogniser's word times."""
    words = all_words(doc)
    tm = doc["time"]
    rel = lambda t: (t - tm["offset"]) / tm["rate"] - tm["file_start"]          # event time -> seconds into the sound
    ev = lambda t: round(tm["rate"] * (tm["file_start"] + t) + tm["offset"], 3)
    placed = None
    if pauses is not None:
        placed = place_pauses([{"word": w["word"], "start": rel(w["start"]), "end": rel(w["end"])} for w in words], pauses)
    cuts = []
    for i in range(len(words) - 1):
        a, b = words[i], words[i + 1]
        gap = max(0.0, b["start"] - a["end"])
        if placed is not None:
            p0, p1 = (ev(t) for t in placed[i]) if i in placed else (None, None)
        else:
            p0, p1 = (a["end"], b["start"]) if gap >= MIN_PAUSE else (None, None)
        pause = round(p1 - p0, 3) if p0 is not None else 0.0
        last = a["word"].rstrip("\"'”’)]")
        kind = "sentence" if ends_sentence(a["word"]) else "clause" if last[-1:] in ",;:" else "pause"
        turn = a.get("who") != b.get("who")
        if kind != "sentence" and pause < 0.4 and not turn:
            continue
        weight = {"sentence": 1.0, "clause": 0.6, "pause": 0.4}[kind]
        cuts.append({"t": round((p0 + p1) / 2, 3) if p0 is not None else round((a["end"] + b["start"]) / 2, 3),
                     "kind": kind, "pause": pause, "pause_start": p0, "pause_end": p1, "word_gap": round(gap, 3),
                     "score": round(weight * min(1.0, pause / 0.5), 2),
                     "after": " ".join(w["word"] for w in words[max(0, i - 3):i + 1]),
                     "before": " ".join(w["word"] for w in words[i + 1:i + 5])})
        if turn:
            cuts[-1]["turn"] = [a.get("who"), b.get("who")]
    cuts.sort(key=lambda c: c["t"])
    return {"version": 1, "tool": "evwords", "audio": doc["audio"], "time": "event time in seconds, as in the words file",
            "measured_in_sound": placed is not None,
            "fields": {"t": "where to cut: the middle of the pause", "kind": "sentence: after the end of a sentence; "
                       "clause: after a comma; pause: inside a phrase", "pause": "length of quiet in the sound, 0 if none",
                       "word_gap": "gap between the recogniser's word times",
                       "score": "0 to 1: (1 sentence, 0.6 clause, 0.4 pause) x min(1, pause / 0.5 s)",
                       "after": "the words before the cut", "before": "the words after it",
                       "turn": "only where the talker changes: [who before, who after]; always listed"},
            "cuts": cuts}


def write_extras(doc, path, pauses=None):
    srt, vtt, cuts = beside(path)
    caps = captions(all_words(doc))
    with open(srt, "w", encoding="utf-8") as f:
        for n, (t0, t1, text) in enumerate(caps, 1):
            f.write(f"{n}\n{stamp(t0, ',')} --> {stamp(t1, ',')}\n{two_lines(text)}\n\n")
    with open(vtt, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for t0, t1, text in caps:
            f.write(f"{stamp(t0, '.')} --> {stamp(t1, '.')}\n{two_lines(text)}\n\n")
    c = find_cuts(doc, pauses)
    with open(cuts, "w", encoding="utf-8") as f:
        f.write(json.dumps({k: v for k, v in c.items() if k != "cuts"}, indent=1, ensure_ascii=False)[:-2]
                + ',\n "cuts": [\n  ' + ",\n  ".join(json.dumps(k, ensure_ascii=False) for k in c["cuts"]) + "\n ]\n}\n")
    good = sum(k["kind"] == "sentence" and k["pause"] >= 0.3 for k in c["cuts"])
    print(f"wrote {srt}, {vtt} ({len(caps)} captions) and {cuts} ({len(c['cuts'])} cuts, "
          f"{good} between sentences with a pause of 0.3 s or more)")


def read_words(path):
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        die(f"cannot read {path}: {e}")
    if not isinstance(doc, dict) or "segments" not in doc:
        die(f"{path} is not a words file written by evwords")
    glue(doc["segments"])                 # files from before words were joined at punctuation
    return doc


def heard(doc, audio=None):
    """(pauses, quiet flags) measured in the sound the words came from; (None, None) when the
    sound file is not there."""
    audio = audio or doc.get("audio")
    if audio and os.path.isfile(audio):
        return listen(load_audio(audio, doc.get("channel") if isinstance(doc.get("channel"), int) else None))
    note("the sound file is not there: pauses are taken from the word times")
    return None, None


def pauses_of(doc, audio=None):
    return heard(doc, audio)[0]


def cmd_remake(a):
    doc = read_words(a.words)
    write_extras(doc, a.words, pauses_of(doc, a.audio))
    return 0


# ---------------------------------------------------------------- compare

NUMBER = {w: str(n) for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
NUMBER.update({w: str(30 + 10 * n) for n, w in enumerate("thirty forty fifty sixty seventy eighty ninety".split())})
FILLER = {"uh", "um", "er", "ah", "eh", "mm", "hmm", "mhm", "uhm", "erm", "oh"}


def plain(word):
    """A written word as it is compared: lower case, no punctuation, numbers as digits. May be
    several tokens ("wide-band") or none ("-")."""
    w = word.lower().replace("’", "'").replace("%", " percent ").replace("&", " and ")
    w = re.sub(r"(?<=\d),(?=\d{3})", "", w).replace("'", "")
    return [NUMBER.get(t, t) for t in re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", w)]


def side(words, idx):
    """The written words idx[0]..idx[-1] of one transcript as one piece."""
    if not idx:
        return None
    ws = words[idx[0]:idx[-1] + 1]
    return {"start": ws[0]["start"], "end": ws[-1]["end"], "text": " ".join(w["word"] for w in ws),
            "confidence": round(min(w.get("confidence", 1.0) for w in ws), 3)}


def differences(A, B):
    """Line up two word lists. Returns (places that differ, tokens the same, tokens in A, tokens in B,
    median of t_B - t_A over the words that match)."""
    ta = [(t, i) for i, w in enumerate(A) for t in plain(w["word"])]
    tb = [(t, i) for i, w in enumerate(B) for t in plain(w["word"])]
    sm = difflib.SequenceMatcher(None, [t for t, _ in ta], [t for t, _ in tb], autojunk=False)
    out, same, shift = [], 0, []
    for op, i0, i1, j0, j1 in sm.get_opcodes():
        if op == "equal":
            same += i1 - i0
            shift += [B[tb[j0 + k][1]]["start"] - A[ta[i0 + k][1]]["start"] for k in range(0, i1 - i0, 5)]
            continue
        sa, sb = [t for t, _ in ta[i0:i1]], [t for t, _ in tb[j0:j1]]
        if "".join(sa) == "".join(sb):                      # "band gap" and "bandgap": spacing only
            same += len(sa)
            continue
        a = side(A, sorted({i for _, i in ta[i0:i1]}))
        b = side(B, sorted({i for _, i in tb[j0:j1]}))
        # context from A; where A has nothing here, its neighbours are around token i0
        ia0 = ta[i0][1] if i0 < len(ta) else len(A)
        ia1 = ta[i1 - 1][1] + 1 if i1 > i0 else ia0
        out.append({"t": (a or b)["start"], "kind": "changed" if a and b else "only in A" if a else "only in B",
                    "sure": all(s["confidence"] >= LOW for s in (a, b) if s),
                    "filler": all(t in FILLER for t in sa + sb),
                    "a": a, "b": b,
                    "before": " ".join(w["word"] for w in A[max(0, ia0 - 4):ia0]),
                    "after": " ".join(w["word"] for w in A[ia1:ia1 + 4])})
    return out, same, len(ta), len(tb), float(np.median(shift)) if shift else 0.0


def cmd_compare(a):
    da, db = read_words(a.a), read_words(a.b)
    A, B = all_words(da), all_words(db)
    # only the stretch of time both recordings cover can be compared
    sa = da.get("part") or da.get("span") or ([A[0]["start"], A[-1]["end"]] if A else [0, 0])
    sb = db.get("part") or db.get("span") or ([B[0]["start"], B[-1]["end"]] if B else [0, 0])
    t0, t1 = max(sa[0], sb[0]) - a.slack, min(sa[1], sb[1]) + a.slack
    inside = lambda W: [w for w in W if t0 <= (w["start"] + w["end"]) / 2 <= t1]
    A2, B2 = inside(A), inside(B)
    diffs, same, na, nb, shift = differences(A2, B2)
    real = [d for d in diffs if not d["filler"]]
    sure = [d for d in real if d["sure"]]
    res = {"version": 1, "tool": "evwords", "a": os.path.abspath(a.a), "b": os.path.abspath(a.b),
           "compared": [round(t0, 3), round(t1, 3)], "words_a": len(A2), "words_b": len(B2),
           "outside_a": len(A) - len(A2), "outside_b": len(B) - len(B2),
           "same": same, "same_share": round(2 * same / max(1, na + nb), 4),
           "median_time_shift": round(shift, 3),
           "places": len(diffs), "sure": len(sure), "unsure": len(real) - len(sure), "fillers": len(diffs) - len(real),
           "differences": diffs}
    print(f"A: {a.a}: {len(A2)} words\nB: {a.b}: {len(B2)} words")
    print(f"compared {clock(t0)} to {clock(t1)} (event time); {100 * res['same_share']:.1f}% of the words are the same")
    if len(A) - len(A2) or len(B) - len(B2):
        print(f"outside the time both cover, not compared: {len(A) - len(A2)} words of A, {len(B) - len(B2)} of B")
    if abs(shift) > 1.0:
        print(f"warning: the same words are {shift:+.1f} s apart: the two files are not on one clock")
    print(f"{len(diffs)} places differ: {len(sure)} where the recogniser was sure on both sides, "
          f"{len(real) - len(sure)} where it was unsure, {len(diffs) - len(real)} fillers (um, uh)")
    for d in diffs:
        if d["filler"] and not a.all:
            continue
        mark = "filler" if d["filler"] else "sure  " if d["sure"] else "unsure"
        fa = f'"{d["a"]["text"]}" ({d["a"]["confidence"]:.2f})' if d["a"] else "nothing"
        fb = f'"{d["b"]["text"]}" ({d["b"]["confidence"]:.2f})' if d["b"] else "nothing"
        print(f"  {clock(d['t'])} {mark}  A: {fa}   B: {fb}   [... {d['before']} | {d['after']} ...]")
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
        print("wrote", a.output)
    return 1 if real else 0


# ---------------------------------------------------------------- who is talking

def label(words, stretches):
    """Give each word "who": the talker when it was said, from stretches [{start, end, who}] in
    event time (evmix.py writes them in segments.json: speaker, audience, nobody). A word said
    where nobody was heard talking takes the talker of the word before it. One or two words on
    their own inside another talker's run are taken as that talker's, and so are three or four in
    the middle of a sentence. A change of talker is moved to
    the nearest end of a sentence, or else pause, up to 1.5 s and 5 words away. Returns the turns."""
    rows = sorted((s for s in stretches if s.get("who") and s["who"] != "nobody"), key=lambda s: s["start"])
    starts = [s["start"] for s in rows]
    who = []
    for w in words:
        t = (w["start"] + w["end"]) / 2
        i = bisect.bisect_right(starts, t)
        # the stretch that holds t; where stretches overlap, the one that started last
        who.append(next((rows[k]["who"] for k in range(i - 1, max(-1, i - 9), -1) if t < rows[k]["end"]), None))
    last = next((x for x in who if x), None)
    if last is None:
        die("no stretch with a talker covers these words: are both files on the event clock?")
    for i, x in enumerate(who):
        last = who[i] = x or last

    def runs():
        out = []
        for i, x in enumerate(who):
            if out and out[-1][2] == x:
                out[-1][1] = i + 1
            else:
                out.append([i, i + 1, x])
        return out
    def absorb(small):
        r = runs()
        for k in range(1, len(r) - 1):
            if small(*r[k][:2]) and r[k - 1][2] == r[k + 1][2]:
                who[r[k][0]:r[k][1]] = [r[k - 1][2]] * (r[k][1] - r[k][0])
    absorb(lambda i0, i1: i1 - i0 <= 2)
    r, edge = runs(), [0]
    for i, _, _ in r[1:]:                               # people take turns between sentences, not inside one
        at, cost = i, 1.5
        for j in range(max(1, i - 5), min(len(words), i + 6)):
            off = abs(words[j]["start"] - words[i]["start"])
            if not ends_sentence(words[j - 1]["word"]):
                off += 0.5 if words[j]["start"] - words[j - 1]["end"] >= 0.3 else 9
            if off < cost:
                at, cost = j, off
        edge.append(max(edge[-1], at))
    for (_, _, x), i0, i1 in zip(r, edge, edge[1:] + [len(words)]):
        who[i0:i1] = [x] * (i1 - i0)
    absorb(lambda i0, i1: i1 - i0 <= 4 and not ends_sentence(words[i0 - 1]["word"]) and not ends_sentence(words[i1 - 1]["word"]))
    for w, x in zip(words, who):
        w["who"] = x
    return [{"who": x, "start": words[i0]["start"], "end": words[i1 - 1]["end"], "words": i1 - i0,
             "begins": " ".join(w["word"] for w in words[i0:min(i1, i0 + 12)])} for i0, i1, x in runs()]


def cmd_label(a):
    doc = read_words(a.words)
    try:
        with open(a.stretches, encoding="utf-8") as f:
            j = json.load(f)
    except (OSError, ValueError) as e:
        die(f"cannot read {a.stretches}: {e}")
    turns = label(all_words(doc), j["segments"] if isinstance(j, dict) else j)
    if len(turns) == 1:
        print(f"every word falls to the {turns[0]['who']}: nobody else spoke, or the stretches missed them. Nothing was marked or written.")
        return 1
    count = {}
    for s in doc["segments"]:
        votes = [w["who"] for w in s["words"]]
        s["who"] = max(sorted(set(votes)), key=votes.count)
        for v in votes:
            count[v] = count.get(v, 0) + 1
    doc["who"] = {"from": os.path.abspath(a.stretches), "words": count, "turns": turns}
    out = a.output or a.words
    write_words(doc, out)
    write_extras(doc, out, pauses_of(doc))
    print(f"{len(turns)} turns; words: " + ", ".join(f"{k} {v}" for k, v in sorted(count.items())))
    for t in turns:
        if t["who"] != "speaker":
            print(f"   {clock(t['start'])} to {clock(t['end'])}  {t['who']}, {t['words']} words: {t['begins']} ...")
    return 0


# ---------------------------------------------------------------- place

def read_pages(paths):
    """Pages of text in order. A file is one page, or several parted by form feeds, as pdftotext writes them."""
    pages = []
    for p in paths:
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                parts = f.read().split("\f")
        except OSError as e:
            die(f"cannot read {p}: {e}")
        if len(parts) > 1 and not parts[-1].strip():
            parts.pop()                       # the last page ends with a form feed too
        pages += parts
    return pages


def spoken_lines(pages):
    """For each page, the lines that may be said aloud: not those found on three or more pages
    (headers, footers, a repeated outline), bare numbers, or references."""
    rows = [[l.strip(" \t•➢▪◦*·–-") for l in text.splitlines()] for text in pages]
    on = {}
    for r in rows:
        for l in set(r):
            on[l] = on.get(l, 0) + 1
    return [[l for l in r if on[l] < 3 and re.search(r"[^\W\d_]{2}", l) and not re.search(r"\bet\.? al\b", l)]
            for r in rows]


def place(words, pages, step=10.0):
    """When was each page talked about? The transcript is cut into 10 s steps; each step is
    scored against each page by the words they share, rare words counting most; then the pages
    are laid along the talk in their own order so that the total score is highest. Returns one
    entry per page: start and end (None if the page got no time), heard_from and heard_to (first
    and last step with shared words), evidence, the shared words, and the page's lines."""
    lines = spoken_lines(pages)
    bags = [{t for l in ls for t in plain(l) if len(t) > 1 and not t[0].isdigit()} for ls in lines]
    on = {}
    for b in bags:
        for t in b:
            on[t] = on.get(t, 0) + 1
    if not words or not on:
        return [{"page": p + 1, "start": None, "end": None, "text": "\n".join(ls)} for p, ls in enumerate(lines)]
    t0 = words[0]["start"]
    nb = int((words[-1]["end"] - t0) // step) + 1
    said = [set() for _ in range(nb)]
    for w in words:
        said[min(nb - 1, int((w["start"] - t0) // step))].update(t for t in plain(w["word"]) if t in on)
    often = {}
    for bag in said:
        for t in bag:
            often[t] = often.get(t, 0) + 1
    # a word counts for more the fewer pages have it, and for nothing if it is said all through the talk (the, of, is)
    weight = {t: (math.log(len(pages) / n) + 0.1) * max(0.0, 1 - often.get(t, 0) / (0.3 * nb)) for t, n in on.items()}
    near = [said[max(0, b - 1)] | said[b] | said[min(nb - 1, b + 1)] for b in range(nb)]      # 30 s around each step
    norm = [math.sqrt(sum(weight[t] for t in bag)) or 1.0 for bag in bags]
    S = np.array([[sum(weight[t] for t in near[b] & bags[p]) / norm[p] for p in range(len(pages))] for b in range(nb)])
    D, back = np.zeros_like(S), np.zeros(S.shape, int)
    D[0] = S[0]
    n = len(pages)
    ahead = np.arange(n)[None, :] - np.arange(n)[:, None]             # ahead[q, p] = p - q
    skip = 0.5 * float(np.median(S[S > 0])) if (S > 0).any() else 0.0
    # moving on from page q to a later page p costs a little for each page skipped; staying wins a tie; no going back
    cost = np.where(ahead > 0, skip * (ahead - 1), np.where(ahead == 0, -1e-6, np.inf))
    for b in range(1, nb):
        cand = D[b - 1][:, None] - cost
        back[b] = np.argmax(cand, axis=0)
        D[b] = S[b] + cand[back[b], np.arange(n)]
    page = [int(np.argmax(D[-1]))]
    for b in range(nb - 1, 0, -1):
        page.append(int(back[b, page[-1]]))
    page.reverse()
    out = []
    for p, ls in enumerate(lines):
        steps = [b for b in range(nb) if page[b] == p]
        heard = [b for b in steps if S[b, p] > 0]
        shared = sorted({t for b in steps for t in near[b] & bags[p] if weight[t] > 0}, key=lambda t: -weight[t])
        out.append({"page": p + 1,
                    "start": round(t0 + steps[0] * step, 3) if steps else None,
                    "end": round(t0 + (steps[-1] + 1) * step, 3) if steps else None,
                    "heard_from": round(t0 + heard[0] * step, 3) if heard else None,
                    "heard_to": round(t0 + (heard[-1] + 1) * step, 3) if heard else None,
                    "evidence": round(float(sum(S[b, p] for b in steps)), 2), "shared": shared[:12],
                    "text": "\n".join(ls)})
    return out


def cmd_place(a):
    doc = read_words(a.words)
    pages = place(all_words(doc), read_pages(a.pages))
    with open(a.output, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "tool": "evwords", "words": os.path.abspath(a.words),
                   "time": "event time in seconds, as in the words file", "pages": pages}, f, indent=1, ensure_ascii=False)
    for p in pages:
        when = f"{clock(p['start'])} to {clock(p['end'])}" if p["start"] is not None else "no time found       "
        print(f"  page {p['page']:3d}  {when}  evidence {p.get('evidence', 0):6.1f}  {' '.join(p.get('shared', [])[:6])}")
    print("wrote", a.output)
    return 0


# ---------------------------------------------------------------- fetch

def cmd_fetch(a):
    need_engine()
    from faster_whisper import download_model
    out = os.path.join(config()["models"], a.model)
    os.makedirs(out, exist_ok=True)
    download_model(a.model, output_dir=out)
    if not os.path.isfile(os.path.join(out, "model.bin")):
        die(f"download of {a.model} did not give a model in {out}")
    print("model ready in", out)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("transcribe", help="speech to words with times")
    s.add_argument("audio")
    s.add_argument("-o", "--output", default="words.json")
    s.add_argument("--hints", action="append", metavar="FILE", help="text about the talk; may be given more than once")
    s.add_argument("--offset", type=float, help="t_event = rate * t_file + offset")
    s.add_argument("--rate", type=float)
    s.add_argument("--event", metavar="EVENT.json", help="take rate and offset from an evsync.py timeline")
    s.add_argument("--model", default="large-v3", help="model name or folder (default large-v3)")
    s.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    s.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1), help="CPU threads (default 8)")
    s.add_argument("--language", default="en", help="language code, or auto (default en)")
    s.add_argument("--channel", type=int, help="use one channel of the file (0 is the first); default mixes all")
    s.add_argument("--start", type=float, help="transcribe from this many seconds into the file")
    s.add_argument("--end", type=float, help="... to this many seconds into the file")
    s.add_argument("--beam", type=int, default=5)
    s.add_argument("--batch", type=int, default=0, metavar="N",
                   help="0 works through the sound in order (default); N recognises N clips at once: faster, less exact")
    s.add_argument("--after", metavar="PART.json", help="carry on from the last good pause of the part before")
    s.add_argument("--no-vad", action="store_true", help="with --batch 0: do not skip the stretches without speech")
    s.add_argument("--vad-threshold", type=float, default=0.5, help="lower keeps quieter speech (default 0.5)")
    s.add_argument("--no-context", action="store_true", help="with --batch 0: do not show the recogniser its own previous text")
    s.set_defaults(fn=cmd_transcribe)
    s = sub.add_parser("remake", help="captions and cuts again from a words file")
    s.add_argument("words")
    s.add_argument("--audio", help="the sound file, if it has moved")
    s.set_defaults(fn=cmd_remake)
    s = sub.add_parser("mend", help="do again the stretches of a finished file that cannot be right")
    s.add_argument("words")
    s.add_argument("-o", "--output", help="default: write the words file again, with its captions and cuts")
    s.add_argument("--audio", help="the sound file, if it has moved")
    s.add_argument("--model", help="default: the model the file was made with")
    s.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    s.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    s.set_defaults(fn=cmd_mend)
    s = sub.add_parser("join", help="parts of one recording become one words file")
    s.add_argument("parts", nargs="+")
    s.add_argument("-o", "--output", default="words.json")
    s.set_defaults(fn=cmd_join)
    s = sub.add_parser("compare", help="where two transcripts differ")
    s.add_argument("a"); s.add_argument("b")
    s.add_argument("-o", "--output", metavar="diff.json")
    s.add_argument("--all", action="store_true", help="also list the places where only fillers differ")
    s.add_argument("--slack", type=float, default=1.0, help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("place", help="when each page of text was talked about")
    s.add_argument("words")
    s.add_argument("pages", nargs="+", help="text files: one page each, or pages parted by form feeds")
    s.add_argument("-o", "--output", default="pages.json")
    s.set_defaults(fn=cmd_place)
    s = sub.add_parser("label", help="mark who is talking, from a list of stretches")
    s.add_argument("words")
    s.add_argument("stretches", help="JSON with segments [{start, end, who}] in event time, as evmix.py writes")
    s.add_argument("-o", "--output", help="default: write the words file again, with its captions and cuts")
    s.set_defaults(fn=cmd_label)
    s = sub.add_parser("fetch", help="download a model")
    s.add_argument("model")
    s.set_defaults(fn=cmd_fetch)
    a = p.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
