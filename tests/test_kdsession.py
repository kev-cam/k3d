"""Known alignments in the old (single timeline, frame numbers) and new (sequences, timecode) layouts."""
import json, os, subprocess, sys, tempfile
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = tempfile.mkdtemp()
prof = '<profile frame_rate_num="25" frame_rate_den="1"/>'
P = lambda i, r, x="", t="producer": f'<{t} id="{i}"><property name="resource">{r}</property>{x}</{t}>'
# camA: timeline = source+0. camB source 100 s sits at timeline 40 s -> offset -60. One B clip nudged 5 s (short).
old = f'''<mlt root="/gone/away">{prof}{P("1","a.mp4")}{P("2_v","b.MTS")}{P("3","s.JPG")}{P("4","2:b.MTS",'<property name="mlt_service">timewarp</property>')}
<playlist id="main bin"><entry producer="1" in="0" out="9"/><entry producer="2_v" in="0" out="9"/></playlist>
<playlist id="p1"><entry producer="1" in="0" out="4999"/></playlist>
<playlist id="p2"><blank length="1000"/><entry producer="2_v" in="2500" out="3499"/><entry producer="3" in="0" out="249"/>
<entry producer="2_v" in="3750" out="3999"/><entry producer="2_v" in="4125" out="4174"/><entry producer="4" in="0" out="99"/></playlist>
<tractor id="t"><track producer="p1"/><track producer="p2"/></tractor></mlt>'''
prox = '<property name="kdenlive:originalurl">b.MTS</property>'
seq = lambda u, a, b: f'''<playlist id="{u}a">{a}</playlist><tractor id="{u}ta"><track producer="{u}a"/></tractor>
<playlist id="{u}b">{b}</playlist><tractor id="{u}tb"><track producer="{u}b"/></tractor>
<tractor id="{{{u}}}"><property name="kdenlive:uuid">{{{u}}}</property><track producer="{u}ta"/><track producer="{u}tb"/></tractor>'''
new = f'''<mlt root="">{prof}{P("c0","a.mp4",t="chain")}{P("c1","/cache/proxy/1.mov",prox,"chain")}{P("c2","c.wav",t="chain")}
{seq("s1",'<entry producer="c0" in="00:00:10.000" out="00:01:09.960"/>','<blank length="00:00:02.000"/><entry producer="c1" in="00:00:00.000" out="00:00:19.960"/>')}
{seq("s2",'<entry producer="c2" in="00:00:00.000" out="00:00:59.960"/>','<blank length="00:00:00.000"/>')}
<tractor id="proj"><track producer="{{s1}}"/></tractor></mlt>'''
for n, x in (("old", old), ("new", new), ("bad", "<mlt>")):
    open(f"{D}/{n}.kdenlive", "w").write(x)
open(f"{D}/a.mp4", "w").close(); os.mkdir(f"{D}/m"); open(f"{D}/m/b.MTS", "w").close()
r = subprocess.run([sys.executable, f"{here}/kdsession.py", D, "--media", f"{D}/m", "-o", f"{D}/o.json"], capture_output=True, text=True)
print(r.stdout, r.stderr)
j = {os.path.basename(p["project"]): p for p in json.load(open(f"{D}/o.json"))["projects"]}
o, n = j["old.kdenlive"], j["new.kdenlive"]
assert r.returncode == 1 and set(j) == {"old.kdenlive", "new.kdenlive"}      # broken file reported, not fatal
assert len(o["alignment"]) == 1 and o["alignment"][0]["offset"] == -60.0
assert 0.9 < o["alignment"][0]["agreement"] < 1
assert [s["kind"] for s in o["sources"]] == ["video", "video", "still"] and o["speed_changed"] == [f"{D}/b.MTS"]
assert o["sources"][0]["exists"] and o["sources"][1]["candidates"] == [f"{D}/m/b.MTS"]
# B source 0 at timeline 2 = A source 12; separate sequences must not be paired
assert [(os.path.basename(q["cam"]), q["offset"]) for q in n["alignment"]] == [("b.MTS", 12.0)]
print("PASS")
