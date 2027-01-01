# SPDX-License-Identifier: GPL-3.0-or-later
"""Known sentences spoken by a synthetic voice: are the words right, and their times?
Also: compare finds a planted difference and ignores case and punctuation; pauses are measured in
the sound; captions keep every word. The speech checks are skipped, saying why, when the recogniser,
its model or the synthetic voice is not installed; the other checks always run."""
import json, os, re, subprocess, sys, tempfile, time
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

S = 16000
TOL = 0.30       # a word's start and end must be within this of the truth, in seconds
rng = np.random.default_rng(3)
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, here)
import evwords
tool = [sys.executable, os.path.join(here, "evwords.py")]
D = tempfile.mkdtemp()
bad = 0
RATE, OFFSET = 1.0001, 100.0           # event time = RATE * file time + OFFSET
ev = lambda t: RATE * t + OFFSET


def check(ok, what):
    global bad
    print("PASS" if ok else "FAIL", what)
    bad += not ok


def run(*args):
    r = subprocess.run(tool + list(args), capture_output=True, text=True)
    if r.returncode not in (0, 1):
        print(r.stdout, r.stderr)
    return r


def doc(words, audio="none.wav", rate=1.0, offset=0.0):
    """A words file by hand: words = [(text, start, end, confidence)], one segment per sentence."""
    segs, cur = [], []
    for w, t0, t1, c in words:
        cur.append({"word": w, "start": round(t0, 3), "end": round(t1, 3), "confidence": c})
        if w[-1] in ".?!":
            segs.append(cur); cur = []
    if cur:
        segs.append(cur)
    return {"version": 1, "tool": "evwords", "audio": audio,
            "time": {"rate": rate, "offset": offset, "file_start": 0.0},
            "segments": [{"id": n, "start": s[0]["start"], "end": s[-1]["end"], "text": " ".join(w["word"] for w in s),
                          "confidence": 0.9, "words": s} for n, s in enumerate(segs)]}


def timed(text, conf=0.95, t=1.0):
    """Give each written word a time, 0.3 s a word."""
    out = []
    for w in text.split():
        out.append((w, t, t + 0.25, conf)); t += 0.3
    return out


# ---- compare: a planted difference is found; case, punctuation, spacing and number style are not
base = "Hello, world. The supply gives ten volts to the wide-band amplifier, um, and the bandgap is large."
same = "hello world! the supply gives 10 volts to the wide band amplifier and the band gap is LARGE"
planted = "Hello, world. The supply gives ten bolts to the wide-band amplifier, um, and the bandgap is."
evwords.write_words(doc(timed(base)), f"{D}/a.json")
evwords.write_words(doc(timed(same)), f"{D}/same.json")
pw = timed(planted)
evwords.write_words(doc(pw), f"{D}/planted.json")
evwords.write_words(doc([(w, t0, t1, 0.2 if w == "bolts" else c) for w, t0, t1, c in pw]), f"{D}/doubt.json")

r = run("compare", f"{D}/a.json", f"{D}/same.json", "-o", f"{D}/d0.json")
d = json.load(open(f"{D}/d0.json"))
check(r.returncode == 0 and d["sure"] == 0 and d["unsure"] == 0 and d["fillers"] == 1,
      f"compare: case, punctuation, spacing, '10' for 'ten' are not differences; a dropped 'um' is only a filler "
      f"(status {r.returncode}, {d['places']} place)")

r = run("compare", f"{D}/a.json", f"{D}/planted.json", "-o", f"{D}/d1.json")
d = json.load(open(f"{D}/d1.json"))
real = [x for x in d["differences"] if not x["filler"]]
hit = [x for x in real if x["kind"] == "changed" and x["a"]["text"] == "volts" and x["b"]["text"] == "bolts"]
gone = [x for x in real if x["kind"] == "only in A" and evwords.plain(x["a"]["text"]) == ["large"]]
t_volts = 1.0 + 0.3 * base.split().index("volts")
check(r.returncode == 1 and len(real) == 2 and len(hit) == 1 and len(gone) == 1 and hit[0]["sure"]
      and abs(hit[0]["t"] - t_volts) < 1e-6,
      f"compare: planted 'volts' -> 'bolts' found at {hit[0]['t'] if hit else '?'} s (true {t_volts:.1f}), "
      f"a dropped word found, nothing else ({len(real)} places, status {r.returncode})")

r = run("compare", f"{D}/a.json", f"{D}/doubt.json", "-o", f"{D}/d2.json")
d = json.load(open(f"{D}/d2.json"))
check(r.returncode == 1 and d["sure"] == 1 and d["unsure"] == 1,
      "compare: a difference where the recogniser was unsure is marked unsure")

# ---- hints: names, abbreviations and unusual words are picked, everyday words are not
about = ("Dr. Ada Quillfeather will speak. We are glad to have a full room and we hope that you will all like it. "
         "The talk covers MOSFET drivers at 48 V, the RS-485 bus and electroluminescence. "
         "There will be time to ask about the work at the end of the day. See https://example.org/x.")
g = evwords.glossary(about)
check({"Ada", "Quillfeather", "MOSFET", "RS-485", "electroluminescence"} <= set(g)
      and not {"The", "talk", "room", "work", "We", "Dr", "https", "example"} & set(g),
      f"hints: names, abbreviations and unusual words found in a text: {', '.join(g)}")
h = evwords.hint_sentences(about, budget=40)
check(h == "Dr. Ada Quillfeather will speak. The talk covers MOSFET drivers at 48 V, the RS-485 bus and electroluminescence.",
      f"hints: within a budget, the whole sentences that carry those terms are what the recogniser is shown")

# ---- place: when each page of text was talked about, from the words alone
pages = ["Opening remarks\nWelcome and thanks\nSeminar series 2031",
         "Copper windings\nLitz wire reduces eddy losses\nSeminar series 2031",
         "Ferrite cores\nSaturation flux density\nSeminar series 2031",
         "Thermal design\nHeatsink and airflow\nSeminar series 2031"]
open(f"{D}/deck.txt", "w").write("\f".join(pages) + "\f")
begins = [0.0, 40.0, 130.0, 170.0, 260.0]                  # when the talk moves to each page, and its end
filler = "so you know what we see here is that and then it goes to the next one".split()
spoken, t = [], 0.0
while t < begins[-1]:
    p = max(k for k in range(4) if begins[k] <= t)
    own = [w for l in pages[p].split("\n")[:2] for w in l.split()]
    w = own[int(rng.integers(len(own)))] if rng.random() < 0.12 else filler[int(rng.integers(len(filler)))]
    spoken.append((w, t + 500, t + 500.3, 0.9)); t += 0.5       # event time starts at 500 s here
evwords.write_words(doc(spoken), f"{D}/talk.json")
r = run("place", f"{D}/talk.json", f"{D}/deck.txt", "-o", f"{D}/pages.json")
pj = json.load(open(f"{D}/pages.json"))["pages"] if r.returncode == 0 else []
worst = max([abs(p["start"] - 500 - b) for p, b in zip(pj[1:], begins[1:])] + [0]) if len(pj) == 4 and all(p["start"] is not None for p in pj) else 1e9
check(len(pj) == 4 and worst <= 15 and "Seminar" not in pj[1]["text"] and "Litz" in pj[1]["text"],
      f"place: four pages of text laid along a talk from its words, each page's start within {worst:.0f} s "
      f"of the truth (limit 15); the line repeated on every page is left out")

# ---- label: who is talking, from a list of stretches
turns = [("speaker", 200.0, "So that is the result. Any questions?"),
         ("audience", 204.0, "Yes, what about the cost of the parts?"),
         ("speaker", 208.5, "Good question. It is low. Thank you.")]
spoken = [(w, t + 0.4 * k, t + 0.4 * k + 0.3, 0.9) for _, t, text in turns for k, w in enumerate(text.split())]
evwords.write_words(doc(spoken), f"{D}/qa.json")
json.dump({"segments": [{"start": 199.5, "end": 203.0, "who": "speaker"}, {"start": 203.0, "end": 203.9, "who": "nobody"},
                        {"start": 203.9, "end": 207.3, "who": "audience"}, {"start": 207.3, "end": 208.4, "who": "nobody"},
                        {"start": 208.95, "end": 215.0, "who": "speaker"},           # heard one word late
                        {"start": 201.25, "end": 201.55, "who": "audience"}]},       # a cough: one word's worth
          open(f"{D}/who.json", "w"))
r = run("label", f"{D}/qa.json", f"{D}/who.json")
q = json.load(open(f"{D}/qa.json")) if r.returncode == 0 else {"who": {"turns": []}, "segments": []}
srt = open(f"{D}/qa.srt").read() if r.returncode == 0 else ""
qc = json.load(open(f"{D}/qa.cuts.json"))["cuts"] if r.returncode == 0 else []
check([(t["who"], t["words"]) for t in q["who"]["turns"]] == [(w, len(text.split())) for w, _, text in turns]
      and all(w["who"] == "speaker" for w in q["segments"][0]["words"])
      and "[Audience] Yes," in srt and "[Speaker] Good" in srt and srt.count("[") == 2 and [c["turn"] for c in qc if "turn" in c] == [["speaker", "audience"], ["audience", "speaker"]]
      and all(len(l) <= 42 for l in srt.splitlines()),
      "label: words marked speaker or audience from a list of stretches; a one-word blip is not a turn and "
      "a change heard one word late is put between the sentences; "
      "captions mark the two changes of talker and cuts list them")

before = open(f"{D}/a.json").read()
json.dump([{"start": 0.0, "end": 99.0, "who": "speaker"}], open(f"{D}/one.json", "w"))
r = run("label", f"{D}/a.json", f"{D}/one.json")
check(r.returncode == 1 and "Nothing was marked" in r.stdout and open(f"{D}/a.json").read() == before,
      "label: stretches that name only the speaker leave the file as it was")

# ---- weed: what the recogniser made up is left out and listed; unsure but real words stay
def seg(text, conf, word_conf, t0, dur):
    ws = text.split()
    return {"start": t0, "end": t0 + dur, "text": text, "confidence": conf,
            "words": [{"word": w, "start": t0 + dur * k / len(ws), "end": t0 + dur * (k + 1) / len(ws), "confidence": word_conf}
                      for k, w in enumerate(ws)]}

segs = [seg("In addition to the large figure", 0.08, 0.15, 0.0, 30.0),     # an echo of a hint: given no chance at all
        seg("Good evening everybody .", 0.8, 0.9, 40.0, 1.6),               # real, with a stray full stop as a word
        seg(".", 0.7, 0.5, 43.0, 0.1),
        seg("and then we talk about the use", 0.45, 0.3, 50.0, 0.04),       # seven unsure words in 40 ms
        seg("Thank you.", 0.3, 0.45, 60.0, 0.8)]                            # unsure, but there is time to say it
left = evwords.weed(segs)
check([s["text"] for s in segs] == ["Good evening everybody", "Thank you."] and len(left) == 2 and len(segs[0]["words"]) == 3
      and left[0]["at"] == 0.0 and left[1]["at"] == 50.0,
      "weed: a segment given no chance, and unsure words with no time to say them, are left out and listed; "
      "a full stop is not a word; unsure but possible words stay")

def quick(text, t0):
    """Words written with no time for them."""
    s = seg(text, 0.8, 0.8, t0, 0.01)
    return s
real = "We open the small window every morning."
segs = [seg(real, 0.9, 0.9, 0.0, 2.5), quick(real, 2.6), seg("Then we eat.", 0.9, 0.9, 5.0, 1.0),
        seg("We do it again.", 0.9, 0.9, 6.5, 1.2), seg("We do it again.", 0.9, 0.9, 7.8, 0.2),           # quick, but it can be said
        quick("The bread is on the table.", 9.0), quick("The bread is on the table.", 12.0)]
left = evwords.weed(segs)
kept = " ".join(s["text"] for s in segs)
check(kept == f"{real} Then we eat. We do it again. We do it again. The bread is on the table. The bread is on the table." and len(left) == 1 and "second time" in left[0]["what"],
      "weed: the copy of a phrase that the sound has no time for is left out; when there is no time for either copy, neither is")

# ---- mend: a stretch written without sentences is done again, and kept only if that helped
def said(text, t0):
    ws = [{"word": w, "start": t0 + 0.3 * k, "end": t0 + 0.3 * k + 0.2, "confidence": 0.9} for k, w in enumerate(text.split())]
    return {"start": ws[0]["start"], "end": ws[-1]["end"], "text": text, "confidence": 0.9, "no_speech": 0.0,
            "compression": 1.0, "words": ws}

def three():
    return [said("This is the first part. It has sentences.", 0.0), said(" ".join(["and so it goes on"] * 12), 10.0),
            said("then it ends well. Thank you.", 40.0)]

calls = []
def again_well(sound, shown, context):
    calls.append((len(sound) / S, shown, context))
    return [said(" ".join(["And so it goes on."] * 12) + " Then it ends well.", 0.5)]

def again_badly(sound, shown, context):
    calls.append((len(sound) / S, shown, context))
    return [said(" ".join(["and so it goes on"] * 12) + " then it ends well.", 0.5)]

segs = three()
notes = evwords.mend(segs, np.zeros(50 * S), 0.0, again_well)
text = " ".join(w["word"] for s in segs for w in s["words"])
# the stretch runs from between 'sentences.' (ends 2.3 s) and 'and' (10.0 s) to between 'well.' (41.1) and 'Thank' (41.2)
ok = (len(calls) == 1 and calls[0][1] == "This is the first part. It has sentences." and abs(calls[0][0] - 35.0) < 0.01
      and text == "This is the first part. It has sentences. " + " ".join(["And so it goes on."] * 12) + " Then it ends well. Thank you."
      and len(notes) == 1 and "done again" in notes[0]["what"] and abs(segs[1]["start"] - (6.15 + 0.5)) < 0.01)
calls, segs = [], three()
notes = evwords.mend(segs, np.zeros(50 * S), 0.0, again_badly)
check(ok and len(calls) == 2 and [c[2] for c in calls] == [True, False] and "did not help" in notes[0]["what"]
      and " ".join(s["text"] for s in segs) == " ".join(s["text"] for s in three()),
      "mend: 64 words written without a full stop are done again, shown the last text with sentences, and replaced; "
      "when doing them again does not help the first words stay")

# ---- mend: a phrase written over and over while real speech goes by is done again; nothing real may be lost for it
def over_and_over():
    real = said("He sat down by the window. Then he read the letter twice.", 0.0)           # 12 words, to 3.5 s
    loop = said(" ".join(["We go to the sea."] * 7), 4.0)                                   # 35 words in no time at all
    for k, w in enumerate(loop["words"]):
        w["start"] = w["end"] = 4.0 + 0.001 * k
    return [real, loop, said("It was late when she came home.", 20.0)]

def finds_speech(sound, shown, context):
    return [said("He sat down by the window. Then he read the letter twice. We go to the sea. The boat was old and the wind was strong.", 0.0)]

def finds_less(sound, shown, context):
    return [said("He sat down.", 0.0)]

segs = over_and_over()
kinds = [k for *_, k in evwords.weak_runs([w for s in segs for w in s["words"]])]
notes = evwords.mend(segs, np.zeros(30 * S), 0.0, finds_speech)
text = " ".join(w["word"] for s in segs for w in s["words"])
worse = over_and_over()
evwords.mend(worse, np.zeros(30 * S), 0.0, finds_less)
left = evwords.weed(worse)
weeded = " ".join(w["word"] for s in worse for w in s["words"])
check(kinds == ["impossible"] and text == "He sat down by the window. Then he read the letter twice. We go to the sea. The boat was old and the "
      "wind was strong. It was late when she came home." and "done again" in notes[0]["what"]
      and weeded == "He sat down by the window. Then he read the letter twice. We go to the sea. It was late when she came home."
      and len(left) == 1 and "over and over" in left[0]["what"],
      "mend: a phrase written seven times over while other speech went by is done again and the speech found; where doing it again "
      "would lose words, the first words stay and only the copies are left out")

def no_sentences_at_first(sound, shown, context):
    text = "He sat down by the window. Then he read the letter twice. We go to the sea. The boat was old. It"
    return [said(text if context else text.replace(".", "").lower(), 0.0)]

segs = over_and_over()
evwords.mend(segs, np.zeros(30 * S), 0.0, no_sentences_at_first)
text = " ".join(w["word"] for s in segs for w in s["words"])
check(text == "He sat down by the window. Then he read the letter twice. We go to the sea. The boat was old. It was late when she came home.",
      "mend: new words that have lost their sentences are not taken when a second try keeps them; no word is doubled at the seam")

# ---- words that were broken at punctuation are one word again
parts = [("It is a one -side, ultra -wide gap of 1 .2 or 10 ,000 in the U .S. at 3 :30 with RS -232 from 5 to -40 and ...so on.",
          "It is a one-side, ultra-wide gap of 1.2 or 10,000 in the U.S. at 3:30 with RS-232 from 5 to -40 and ...so on.")]
segs = [said(a, 0.0) for a, _ in parts]
n = len(segs[0]["words"]); last = segs[0]["words"][4]["end"]
evwords.glue(segs)
got = segs[0]["text"]
check(got == parts[0][1] and segs[0]["words"][3]["word"] == "one-side," and segs[0]["words"][3]["end"] == last
      and len(segs[0]["words"]) == n - 7 and not evwords.ends_sentence("U.S."),
      f"words broken at punctuation are joined, minus signs and dots before a word are not: {got}")

# ---- captions of fast speech: readable lines, long enough on the screen, in step with the speech
talk_ = ("So if you look at the middle curve you can see that the loss does not change much when we go from the small part to the large one, "
         "and that is good news. Right? Okay. Now, the second thing, which I think many of you will ask about, is the cost of the new part. "
         "Yes. It is higher today. But it will come down as more people buy it, and we expect the two lines to cross in about four years. ") * 6
ws, t, r2 = [], 100.0, np.random.default_rng(8)
for w in talk_.split():
    d_ = 0.05 + 0.05 * len(w) * r2.uniform(.8, 1.2)
    ws.append({"word": w, "start": t, "end": t + d_, "confidence": .9})
    t += d_ + (r2.uniform(.2, .7) if w[-1] in ".?" else r2.uniform(.05, .25) if w[-1] == "," else 0.0)
caps = evwords.captions(ws)
shown = [evwords.two_lines(c[2]).split("\n") for c in caps]
secs = np.array([c[1] - c[0] for c in caps])
rate_ = np.array([len(c[2]) for c in caps]) / secs
ends = np.mean([c[2][-1] in ".?,"  for c in caps])
speed = len(talk_) / (ws[-1]["end"] - ws[0]["start"])               # a caption cannot be slower than the talk for long
firsts = {round(w["start"], 6) for w in ws}
check(" ".join(c[2] for c in caps) == talk_.strip() and all(len(l) <= 2 and max(map(len, l)) <= 42 for l in shown)
      and secs.min() >= 0.9 and secs.max() <= 7.0 and all(a[1] < b[0] for a, b in zip(caps, caps[1:]))
      and all(round(c[0], 6) in firsts for c in caps) and np.percentile(rate_, 90) <= 21 and ends >= 0.8,
      f"captions: {len(caps)} captions of quick speech ({speed:.0f} letters a second) keep every word, start with their first word and leave before the next one; "
      f"{secs.min():.1f} to {secs.max():.1f} s on the screen, 9 of 10 at {np.percentile(rate_, 90):.0f} letters a second or less (limit 21), "
      f"{100 * ends:.0f}% end at a comma or the end of a sentence (at least 80)")

# ---- a word put wholly inside a pause is said after it or before it, as the punctuation around it says
def four(*rows):
    return [{"word": w, "start": a, "end": b, "confidence": .9} for w, a, b in rows]
one = four(("good.", 1.0, 1.5), ("And", 1.6, 2.1), ("then", 2.1, 2.3), ("we", 2.3, 2.5))                # quiet from 1.5 to 2.15
two = four(("we", 1.0, 1.2), ("go", 1.2, 1.44), ("up.", 1.44, 1.9), ("Now", 2.1, 2.5))                  # quiet from 1.5 to 2.05
evwords.settle(one, [(1.5, 2.15)]); evwords.settle(two, [(1.5, 2.05)])
six = four(("end.", 1.0, 1.5), ("As", 1.5, 1.6), ("you", 1.6, 1.7), ("go", 1.7, 1.8), ("to", 1.8, 1.9), ("high", 1.9, 2.1), ("heat", 2.1, 2.9))
evwords.settle(six, [(1.5, 2.15)])
late = four(("It", 1.0, 1.2), ("is", 1.2, 1.5), ("glue.", 1.6, 2.0), ("Yes", 2.1, 2.5))                 # quiet from 1.5 to 2.05
evwords.settle(late, [(1.5, 2.05)])
check(one[0]["end"] == 1.5 and abs(one[1]["start"] - 2.15) < 1e-6 and abs(one[3]["end"] - 2.5) < 1e-6 and two[2]["end"] == 1.5 and two[3]["start"] in (2.05, 2.1)
      and six[1]["start"] == 2.15 and abs(six[-1]["end"] - 2.9) < 1e-6 and not evwords.crammed(six)
      and abs(late[2]["end"] - 1.5) < 1e-6 and late[0]["start"] >= 1.0 and late[2]["end"] - late[2]["start"] >= 0.1 and late[3]["start"] >= 2.05
      and all(a["end"] <= b["start"] + 1e-9 for W_ in (one, two, six, late) for a, b in zip(W_, W_[1:])),
      "pauses: words written wholly inside a pause are moved out of it, to the side their sentence is on, and share the time there")

held = four(("Thank", 1.0, 24.0), ("you.", 24.1, 30.0), ("Slowly", 31.0, 32.6))
evwords.settle(held, [])
check(held[0]["end"] == 24.0 and held[0]["start"] > 23.0 and held[1]["start"] == 24.1 and held[1]["end"] < 25.0 and held[2]["start"] == 31.0,
      "pauses: a word stretched over many seconds of other sound is cut to the time it takes to say; a slow word stays")

# ---- pauses are measured in the sound, not taken from the recogniser's word times; captions
def burst(n):                       # one 'word': band noise under a smooth envelope
    return sosfilt(butter(2, [200, 3500], "bandpass", fs=S, output="sos"), rng.standard_normal(n)) * np.hanning(n)

plan = [("One", .05), ("two", .05), ("three", .05), ("four.", .90),            # sentence, 0.9 s pause
        ("Five", .05), ("six,", .60), ("seven", .05), ("eight", .70),          # comma 0.6 s; mid-phrase 0.7 s
        ("nine", .05), ("ten.", .50),                                          # sentence, 0.5 s pause
        ("This", .04), ("sentence", .04), ("is", .04), ("made", .04), ("long", .04), ("enough", .04), ("that", .04),
        ("it", .04), ("cannot", .04), ("fit", .04), ("in", .04), ("one", .04), ("caption", .04), ("of", .04),
        ("two", .04), ("short", .04), ("lines,", .04), ("so", .04), ("it", .04), ("has", .04), ("to", .04),
        ("be", .04), ("split.", .0)]
x = np.zeros(S * 30); t = 1.0; true = []
for w, gap in plan:
    n = int(rng.uniform(.25, .4) * S)
    x[int(t * S):int(t * S) + n] += burst(n)
    true.append((w, t, t + n / S, gap)); t += n / S + gap
x = x[:int((t + 1) * S)]
x = x / abs(x).max() * .5 + rng.standard_normal(len(x)) * .5 * 10 ** (-50 / 20)
wavfile.write(f"{D}/p.wav", S, (x * 32767).astype(np.int16))
given = []
for k, (w, t0, t1, gap) in enumerate(true):
    before = true[k - 1][3] if k else 0.0
    if gap > .3:                     # the recogniser's habit: a word before a pause runs on into it,
        t1 += 0.6 * gap
    if before > .3:                  # and the word after a pause starts early
        t0 -= 0.3 * before
    given.append((w, ev(t0), ev(t1), 0.9))
evwords.write_words(doc(given, f"{D}/p.wav", RATE, OFFSET), f"{D}/p.words.json")
r = run("remake", f"{D}/p.words.json")
cuts = json.load(open(f"{D}/p.cuts.json"))["cuts"] if r.returncode == 0 else []
want = [(i, true[i][2], true[i + 1][1], k) for i, k in ((3, "sentence"), (5, "clause"), (7, "pause"), (9, "sentence"))]
worst, ok = 0.0, len(cuts) == len(want)
for c, (i, p0, p1, kind) in zip(cuts, want):
    ok &= c["kind"] == kind and ev(p0) < c["t"] < ev(p1)
    if c["pause_start"] is None:
        ok = False
    else:
        worst = max(worst, abs(c["pause_start"] - ev(p0)), abs(c["pause_end"] - ev(p1)))
check(ok and worst < 0.08, f"cuts: {len(cuts)} of {len(want)} pauses found with the right kind, each cut inside the true "
      f"pause, pause edges within {worst * 1e3:.0f} ms (limit 80) although the word times given were up to 0.5 s out")

def read_caps(path, point):
    caps = []
    for block in open(path, encoding="utf-8").read().replace("WEBVTT", "").strip().split("\n\n"):
        lines = [l for l in block.strip().split("\n") if l]
        k = next(n for n, l in enumerate(lines) if "-->" in l)
        a, b = (sum(float(p) * m for p, m in zip(s.replace(point, ".").split(":"), (3600, 60, 1))) for s in lines[k].split(" --> "))
        caps.append((a, b, lines[k + 1:]))
    return caps

srt, vtt = read_caps(f"{D}/p.words.srt", ","), read_caps(f"{D}/p.words.vtt", ".")
text = " ".join(" ".join(c[2]) for c in srt)
check(open(f"{D}/p.words.vtt").read().startswith("WEBVTT") and srt == vtt and len(srt) >= 4
      and text == " ".join(w for w, *_ in true)
      and all(len(c[2]) <= 2 and all(len(l) <= 42 for l in c[2]) for c in srt)
      and all(a < b for a, b, _ in srt) and all(srt[k][1] <= srt[k + 1][0] for k in range(len(srt) - 1))
      and abs(srt[0][0] - ev(true[0][1])) < 0.002,
      f"captions: {len(srt)} captions in .srt and .vtt keep every word in order, at most two lines of 42, "
      f"times in event time and never overlapping")

# ---- speech: needs the recogniser, a model and a synthetic voice
def voice(text, k):
    p = f"{D}/say{k}"
    open(p + ".txt", "w").write(text)
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"flite=textfile={p}.txt:voice=slt",
                        "-ar", str(S), "-ac", "1", p + ".wav"], capture_output=True)
    if r.returncode:
        return None
    y = wavfile.read(p + ".wav")[1].astype(np.float64) / 32768
    e = np.convolve(np.abs(y), np.ones(160) / 160, "same") > 0.02 * np.abs(y).max()
    i = np.flatnonzero(e)
    return y[i[0]:i[-1] + 1]                       # the speech alone: its first to its last sound

why = None
models = [os.environ.get("EVWORDS_TEST_MODEL")] if os.environ.get("EVWORDS_TEST_MODEL") else \
         ["small.en", "base.en", "small", "base", "medium.en", "medium", "large-v3-turbo", "large-v3"]
model = next((m for m in models if evwords.model_path(m)), None)
if not evwords.engine_python():
    why = "faster-whisper is not installed in this Python, and no other Python is named in EVWORDS_PYTHON or ~/.config/evwords.json"
elif not model:
    why = f"none of the models {', '.join(models)} is installed in {evwords.config()['models']} (evwords.py fetch small.en)"
elif voice("test", 0) is None:
    why = "this ffmpeg has no flite voice to make the test speech"
if why:
    print("SKIP speech checks:", why)
    sys.exit(bad)

sentences = ["The quick brown fox jumps over the lazy dog.",
             "We will meet again on Monday morning at the station.",
             "Please bring the blue folder and the long cable to the meeting room.",
             "The power supply delivers a steady voltage to the motor."]
single = ["seven", "yellow", "tables", "under", "water"]         # spoken one at a time: every word's time is known


def talk(sents, path, gain=1.0, cut_bass=False):
    """Lay the sentences out with known pauses. Returns the true (text, start, end) of each piece."""
    parts, t, n = [], 1.0, 0
    layout = [(sents[0], .9), (sents[1], 1.3)] + [(w, .5) for w in single[:-1]] + [(single[-1], 1.1), (sents[2], .7), (sents[3], 1.0)]
    buf = np.zeros(S * 120)
    for text, pause in layout:
        y = voice(text, n := n + 1)
        buf[int(t * S):int(t * S) + len(y)] += y
        parts.append((text, t, t + len(y) / S)); t += len(y) / S + pause
    buf = buf[:int(t * S)] + np.random.default_rng(5).standard_normal(int(t * S)) * 1e-3     # the same faint noise each time
    if cut_bass:
        buf = sosfilt(butter(2, 100, "highpass", fs=S, output="sos"), buf)
    buf = buf * gain
    wavfile.write(path, S, (np.clip(buf, -1, 1) * 32767).astype(np.int16))
    return parts

def start(*args):
    return subprocess.Popen(tool + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finish(p):
    out, err = p.communicate()
    if p.returncode not in (0, 1):
        print(out, err)
    return p.returncode

# the talk; the same talk with one word changed; the unchanged talk after some processing
parts = talk(sentences, f"{D}/t1.wav")
talk([sentences[0], sentences[1].replace("Monday", "Friday")] + sentences[2:], f"{D}/t2.wav")
talk(sentences, f"{D}/t3.wav", gain=0.5, cut_bass=True)
open(f"{D}/hints.txt", "w").write("A test recording about a fox, a folder and a power supply.")
engine = ["--model", model, "--device", "cpu", "--threads", "2"]
clock = ["--offset", str(OFFSET), "--rate", str(RATE)]
hints = ["--hints", f"{D}/hints.txt"]
t0 = time.time()
jobs = [start("transcribe", f"{D}/t1.wav", "-o", f"{D}/t1.json", *engine, *clock, *hints),
        start("transcribe", f"{D}/t1.wav", "-o", f"{D}/pa.json", "--end", str(parts[7][2] + 0.35), *engine, *clock, *hints),
        start("transcribe", f"{D}/t2.wav", "-o", f"{D}/t2.json", *engine, *clock),
        start("transcribe", f"{D}/t3.wav", "-o", f"{D}/t3.json", *engine, *clock)]
codes = [finish(p) for p in jobs]                          # four at once, two threads each
jobs = [start("transcribe", f"{D}/t1.wav", "-o", f"{D}/pb.json", "--after", f"{D}/pa.json", *engine, *hints),
        start("transcribe", f"{D}/t1.wav", "-o", f"{D}/t1c.json", "--batch", "2", *engine, *clock, *hints)]
codes += [finish(p) for p in jobs]
if any(codes):
    check(False, f"transcribe ran six times (exit statuses {codes})"); sys.exit(bad)
j = json.load(open(f"{D}/t1.json"))
W = evwords.all_words(j)
got = [t for w in W for t in evwords.plain(w["word"])]
exp = [t for text, *_ in parts for t in evwords.plain(text)]
import difflib
right = sum(b.size for b in difflib.SequenceMatcher(None, exp, got, autojunk=False).get_matching_blocks())
check(right >= len(exp) - 2 and len(got) <= len(exp) + 2,
      f"speech: {right} of {len(exp)} spoken words recognised in order, {len(got)} written "
      f"({model} on the CPU, {j['speed']['audio_min_per_min']} times real time, test took {time.time() - t0:.0f} s)")

worst, miss, detail = 0.0, 0, []
for text, p0, p1 in parts:
    inside = [w for w in W if ev(p0) - .6 < (w["start"] + w["end"]) / 2 < ev(p1) + .6]
    if not inside:
        miss += 1; continue
    worst = max(worst, abs(inside[0]["start"] - ev(p0)), abs(inside[-1]["end"] - ev(p1)))
    detail.append(f"   {text[:24]!r:28} start {1e3 * (inside[0]['start'] - ev(p0)):+5.0f} ms, end {1e3 * (inside[-1]['end'] - ev(p1)):+5.0f} ms")
    if text in single and evwords.plain(inside[0]["word"]) != evwords.plain(text):
        miss += 1
if miss or worst >= TOL or "-v" in sys.argv:
    print("\n".join(detail))
check(miss == 0 and worst < TOL and abs(j["time"]["offset"] - OFFSET) < 1e-9 and all(0 <= w["confidence"] <= 1 for w in W),
      f"speech: the first and last word of each sentence, and each word spoken alone, start and end within "
      f"{worst * 1e3:.0f} ms of the truth in event time (limit {TOL * 1e3:.0f})")

cuts = json.load(open(f"{D}/t1.cuts.json"))["cuts"]
ok, worst = True, 0.0
for (_, _, p0), (_, p1, _) in zip(parts[:-1], parts[1:]):
    c = [c for c in cuts if ev(p0) - .05 < c["t"] < ev(p1) + .05 and c["pause_start"] is not None]
    ok &= len(c) == 1
    if c:
        worst = max(worst, abs(c[0]["pause_start"] - ev(p0)), abs(c[0]["pause_end"] - ev(p1)))
check(ok and worst < 0.12 and os.path.getsize(f"{D}/t1.srt") > 100 and os.path.getsize(f"{D}/t1.vtt") > 100,
      f"speech: one cut in each of the {len(parts) - 1} true pauses, pause edges within {worst * 1e3:.0f} ms (limit 120); captions written")

# a long recording is done in parts: the second part starts at a pause of the first, and the parts join
ok = run("join", f"{D}/pa.json", f"{D}/pb.json", "-o", f"{D}/joined.json").returncode == 0
began = json.load(open(f"{D}/pb.json"))["part"][0] if ok else -1
in_pause = any(ev(p0) < began < ev(p1) for (_, _, p0), (_, p1, _) in zip(parts[:-1], parts[1:]))
r = run("compare", f"{D}/t1.json", f"{D}/joined.json", "-o", f"{D}/dj.json")
jj = json.load(open(f"{D}/joined.json")) if ok else {"summary": {"words": -1}, "part": []}
check(ok and in_pause and began < ev(parts[7][2]) - 4 and r.returncode == 0 and jj["summary"]["words"] == len(W)
      and jj["part"] == j["part"],
      f"speech: done in two parts (--end, then --after) and joined, the talk has the same {len(W)} words as in one go; "
      f"the second part began in a true pause, {ev(parts[7][2] + 0.35) - began:.1f} s before the first part's end")

# the other way of working: clips cut at pauses, recognised two at a time
r = run("compare", f"{D}/t1.json", f"{D}/t1c.json", "-o", f"{D}/d1c.json")
d = json.load(open(f"{D}/d1c.json"))
jc = json.load(open(f"{D}/t1c.json"))
check(d["sure"] + d["unsure"] <= 1 and jc["engine"]["batch"] == 2 and abs(jc["summary"]["words"] - len(W)) <= 1,
      f"speech: in clips (--batch 2) the talk has the same words as in order but for {d['sure'] + d['unsure']} (limit 1)")

# the same talk with one word changed, and the unchanged talk after some processing
r = run("compare", f"{D}/t1.json", f"{D}/t2.json", "-o", f"{D}/d12.json")
d = json.load(open(f"{D}/d12.json"))
real = [x for x in d["differences"] if not x["filler"]]
t_true = ev(parts[1][1]); t_end = ev(parts[1][2])
hit = [x for x in real if x["a"] and x["b"] and "monday" in evwords.plain(x["a"]["text"]) and "friday" in evwords.plain(x["b"]["text"])]
check(r.returncode == 1 and len(hit) == 1 and len(real) == 1 and t_true < hit[0]["t"] < t_end,
      f"speech: 'Monday' spoken as 'Friday' in a second recording is the one difference compare reports ({len(real)} found)")
r = run("compare", f"{D}/t1.json", f"{D}/t3.json", "-o", f"{D}/d13.json")
d = json.load(open(f"{D}/d13.json"))
check(r.returncode == 0 and d["sure"] + d["unsure"] == 0,
      f"speech: the same talk 6 dB quieter and with the bass cut gives the same words ({d['sure'] + d['unsure']} differences)")
if r.returncode:
    print(r.stdout)
sys.exit(bad)
