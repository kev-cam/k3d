# SPDX-License-Identifier: GPL-3.0-or-later
"""Known alignments in the old (single timeline, frame numbers) and new (sequences, timecode) layouts,
and sources found again by size and hash after being moved or renamed."""
import hashlib, json, os, subprocess, sys, tempfile
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = tempfile.mkdtemp()
prof = '<profile frame_rate_num="25" frame_rate_den="1"/>'
P = lambda i, r, x="", t="producer": f'<{t} id="{i}"><property name="resource">{r}</property>{x}</{t}>'
ident = lambda size, h: (f'<property name="kdenlive:file_size">{size}</property>'
                         f'<property name="kdenlive:file_hash">{h}</property>')
big = bytes(range(256)) * 12000                    # 3 MB: Kdenlive hashes the first and last megabyte
small = b"camera B"
idA = ident(len(big), hashlib.md5(big[:1000000] + big[-1000000:]).hexdigest())
idB = ident(len(small), hashlib.md5(small).hexdigest())
# camA: timeline = source+0. camB source 100 s sits at timeline 40 s -> offset -60. One B clip nudged 5 s (short).
old = f'''<mlt root="/gone/away">{prof}{P("1","a.mp4",idA)}{P("2_v","b.MTS",idB)}{P("3","s.JPG")}{P("4","2:b.MTS",'<property name="mlt_service">timewarp</property>')}
<playlist id="main bin"><entry producer="1" in="0" out="9"/><entry producer="2_v" in="0" out="9"/></playlist>
<playlist id="p1"><entry producer="1" in="0" out="4999"/></playlist>
<playlist id="p2"><blank length="1000"/><entry producer="2_v" in="2500" out="3499"/><entry producer="3" in="0" out="249"/>
<entry producer="2_v" in="3750" out="3999"/><entry producer="2_v" in="4125" out="4174"/><entry producer="4" in="0" out="99"/></playlist>
<tractor id="t"><track producer="p1"/><track producer="p2"/></tractor></mlt>'''
prox = '<property name="kdenlive:originalurl">b.MTS</property>'
seq = lambda u, a, b: f'''<playlist id="{u}a">{a}</playlist><tractor id="{u}ta"><track producer="{u}a"/></tractor>
<playlist id="{u}b">{b}</playlist><tractor id="{u}tb"><track producer="{u}b"/></tractor>
<tractor id="{{{u}}}"><property name="kdenlive:uuid">{{{u}}}</property><track producer="{u}ta"/><track producer="{u}tb"/></tractor>'''
new = f'''<mlt root="D:/Video/Org/2020-01-01">{prof}{P("c0","a.mp4",ident(1,"00"),"chain")}{P("c1","/cache/proxy/1.mov",prox,"chain")}
{P("c2","c.wav",t="chain")}{P("c3","D:/Snaps/x.MP4",t="chain")}{P("c4","locked.mkv",ident(6,"00"),"chain")}
{seq("s1",'<entry producer="c0" in="00:00:10.000" out="00:01:09.960"/>','<blank length="00:00:02.000"/><entry producer="c1" in="00:00:00.000" out="00:00:19.960"/>')}
{seq("s2",'<entry producer="c2" in="00:00:00.000" out="00:00:59.960"/>','<blank length="00:00:00.000"/>')}
<tractor id="proj"><track producer="{{s1}}"/></tractor></mlt>'''
for n, x in (("old", old), ("old_backup0", old), ("new", new), ("bad", "<mlt>")):
    open(f"{D}/{n}.kdenlive", "w").write(x)
os.makedirs(f"{D}/m/sub"); os.makedirs(f"{D}/m/k3d")
for n, x in (("a.mp4", big),                 # where the project says, unchanged
             ("m/b.MTS", b"camera C"),       # right name and size, wrong recording
             ("m/renamed.MTS", small),       # the recording, under another name
             ("m/k3d/b.MTS", small),         # this project's own folder: never looked into
             ("m/sub/b.MTS", small)):        # a second copy, in a folder more like the old one
    open(f"{D}/{n}", "wb").write(x)
open(f"{D}/locked.mkv", "wb").write(b"locked")
os.chmod(f"{D}/locked.mkv", 0)               # right size, but not ours to open (no effect for root)
locked = "present" if os.access(f"{D}/locked.mkv", os.R_OK) else "unreadable"
r = subprocess.run([sys.executable, f"{here}/kdsession.py", D, "--media", f"{D}/m", "-o", f"{D}/o.json"], capture_output=True, text=True)
print(r.stdout, r.stderr)
J = json.load(open(f"{D}/o.json"))
j = {os.path.basename(p["project"]): p for p in J["projects"]}
o, n = j["old.kdenlive"], j["new.kdenlive"]
assert r.returncode == 1 and set(j) == {"old.kdenlive", "old_backup0.kdenlive", "new.kdenlive"}   # broken file reported, not fatal
assert j["old_backup0.kdenlive"]["backup"] and not o["backup"]
assert len(o["alignment"]) == 1 and o["alignment"][0]["offset"] == -60.0
assert 0.9 < o["alignment"][0]["agreement"] < 1
assert [s["kind"] for s in o["sources"]] == ["video", "video", "still"] and o["speed_changed"] == [f"{D}/b.MTS"]
assert o["at_once"] == {"video": 2, "audio": 0} and n["at_once"] == {"video": 2, "audio": 1}
# B source 0 at timeline 2 = A source 12; separate sequences must not be paired
assert [(os.path.basename(q["cam"]), q["offset"]) for q in n["alignment"]] == [("b.MTS", 12.0)]
state = lambda p: {os.path.basename(s["file"]): s["state"] for s in p["sources"]}
assert state(o) == {"a.mp4": "present", "b.MTS": "moved", "s.JPG": "missing"}
b = o["sources"][1]
assert b["now"] == f"{D}/m/sub/b.MTS" and b["copies"] == [f"{D}/m/renamed.MTS", f"{D}/m/sub/b.MTS"]
# a.mp4 is not the file this project used; b.MTS has nothing recorded, so only its name can match
assert state(n) == {"a.mp4": "changed", "b.MTS": "same name only", "c.wav": "missing", "x.MP4": "missing",
                    "locked.mkv": locked if locked == "unreadable" else "changed"}
assert n["sources"][-1]["file"] == "D:/Snaps/x.MP4"             # a Windows path is not relative to the project
assert set(n["sources"][1]["candidates"]) == {f"{D}/m/b.MTS", f"{D}/m/sub/b.MTS"}
assert f"{D}/m/sub/b.MTS" in J["shared_sources"] and len(J["shared_sources"]) == 3
# events are named by folder; Kdenlive's backup folders belong to the event above them
os.makedirs(f"{D}/ev/Org/2020-01-01/.backup"); os.makedirs(f"{D}/ev/Org/2020-01-01/k3d")
os.makedirs(f"{D}/ev/Org/Sub/2021-02-03/KDEnLive")
for n in ("Org/2020-01-01/a", "Org/2020-01-01/k3d/talk", "Org/2020-01-01/.backup/a-1480184903076", "Org/Sub/2021-02-03/KDEnLive/b"):
    open(f"{D}/ev/{n}.kdenlive", "w").write(old)
r = subprocess.run([sys.executable, f"{here}/kdsession.py", f"{D}/ev", "--media", f"{D}/m", "-o", f"{D}/e.json"], capture_output=True, text=True)
print(r.stdout, r.stderr)
E = {e["event"]: e for e in json.load(open(f"{D}/e.json"))["events"]}
assert r.returncode == 0 and set(E) == {"Org/2020-01-01", "Org/Sub/2021-02-03"}
e = E["Org/2020-01-01"]
assert len(e["projects"]) == 1 and e["backups"] == 1 and e["video_at_once"] == 2
assert e["recordings_found"] == [1, 2] and e["stills_found"] == [0, 1]       # a.mp4 is not in --media; b.MTS is
print("PASS")
