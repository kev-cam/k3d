#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""evpeople - people in event recordings: masks, tracks, and a cut-out layer of the speaker.

People were filmed from two or three viewpoints only, so they are not rebuilt in 3D. This tool
(1) masks them out so the room can be modelled without them, (2) follows each person through one
recording and says which one is the speaker, and (3) cuts the speaker out as a video with
transparency, to stand in the rebuilt room as what was really recorded.

  evpeople.py mask  FRAMES_DIR | VIDEO [VIDEO ...]  -o OUTDIR [--fps 2] [--colmap] [--save-frames]
  evpeople.py mask  MASK_DIR --spare-still -o OUTDIR2
  evpeople.py track VIDEO [VIDEO ...] | MASK_DIR  -o TRACK.json [--event EVENT.json] [--fps 5]
  evpeople.py layer VIDEO -o OUT [--start S --duration D] [--track TRACK.json] [--refine sam2]
  evpeople.py join  PART.json PART.json ... -o OUT

Run it with a Python that has PyTorch and torchvision (the detectors); the rest needs numpy, scipy,
Pillow and ffmpeg. With --budget SECONDS a command stops cleanly when the time is up and exits
with status 3; the same command run again carries on where it stopped. --workers N lets N processes
share the GPU for the detecting (masks from saved frames, tracks, the layer's outlines): on a busy
machine one process waits for the CPU and leaves the GPU idle; each loads its own detector (about
2 GB of GPU memory for masks or tracks, 4 GB for the layer with --refine).

Time. "t_cam" is a frame's own timestamp in its file (camera files need not start at 0, and the
files of one long recording keep counting). "t" is event time: t = rate * t_cam + offset, with rate
and offset read from an evsync.py timeline (--event; the file is found there by name, with or
without its extension, so a viewing copy matches its original). Without a timeline t equals t_cam
and the output says "time": "file".

mask
  The input is a folder of frames (jpg, png), or the video files of one recording in order (a
  camera splits a long recording into several files). One 8-bit PNG per frame, white where a person
  is, black elsewhere. A mask is the union of every person outline the detector finds, plus the
  things people carry or hold when they touch a person (bags, cups, bottles, phones, books ...:
  --carry), widened by --widen (a fraction of the picture width, default 0.012). It errs on the
  side of masking too much: low scores count, shadows are not treated specially.
    folder: OUTDIR/<frame name without extension>.png
    video:  OUTDIR/<video name>_<t_cam in ms, 9 digits>.png, one every 1/--fps seconds, and
            OUTDIR/index.json: {"sources": [video ...], "size": [w, h], "white": "people",
            "widen_px", "fps", "time", "clocks": [{"rate", "offset"} per video], "complete",
            "frames": [{"mask", "file": index into "sources", "t_cam", "t", "people", "area"}]}
            ("people" = persons found, "area" = masked fraction of the picture). The frame a
            mask belongs to is the one with that t_cam in that file; --width W makes masks W wide
            from a larger video (a mask then fits a viewing copy of that width, same timestamps).
            --save-frames also writes each frame as <same name>.jpg, so frame and mask are a pair.
            --frames-only (with --save-frames) only reads the video and saves the frames: no
            detector, no GPU. The same command without it then makes the masks from the saved
            frames. Reading a long video takes longer than detecting, so this keeps the time on
            the GPU short.
  --colmap writes what COLMAP's mask_path wants: black where people are, named
  <frame file name>.png (extension kept). --video also writes the masks as a lossless grey video
  (FFV1 in Matroska), one frame per mask in index order, at --fps.
  The detector also takes some things for people: a statue, a doll, a person in a picture on the
  wall. They are masked like people, so the room model loses them. --spare-still reads the masks a
  finished run made from a video (MASK_DIR with its index.json; no detector is needed) and writes
  them again to OUTDIR2 without the blobs that never move: same size and same place to within
  2 px at 960 wide, over at least --still-minutes (default 10), in 70% or more of the samples of
  that stretch. A blob is cleared only while it stands alone. The index there lists the places
  under "still" and counts the cleared blobs per frame under "spared". Look at what it cleared
  before using it: a person can sit that still when seen small from far away.

track
  VIDEOs are the files of one recording, in order; or one folder of masks made with
  --save-frames, whose saved frames are then used (no video is read, --fps is the masks'; the
  frames of a --frames-only run will do, the masks need not exist yet).
  Writes TRACK.json:
    {"version": 1, "time": "event" or "file", "timeline": path or null,
     "files": [{"file", "rate", "offset", "t_cam_first", "t_cam_last"}],
     "source_size": [w, h], "frame_size": [w, h] (as analysed), "fps": samples per second,
     "coordinates": x and y are fractions of the picture width and height, origin top left,
     "keypoint_names": the 17 body points, in order,
     "speaker": id or null,
     "turns": [{"id", "first", "last"}] who is at the front when, in time order (event time),
     "people": [{"id": "p1", "speaker": true/false, "still": true/false,
                 "first", "last": event time of first and last sample, "seconds": time in view,
                 "height": median box height, "score": speaker score, "pieces": parts joined,
                 "t": [...], "t_cam": [...], "file": [index into "files" ...],
                 "box": [[x0, y0, x1, y1] ...], "conf": [detector score ...],
                 "keypoints": [[[x, y, c] * 17] ...]}]}
  One entry per sample in every list. c is the detector's confidence that the point is seen
  (0..1; under 0.5 it is a guess). Identities are stable within the recording: a person who is
  lost (hidden, out of the picture, missed) and found again within --stitch seconds, looking the
  same and in a plausible place, keeps the id. Someone who leaves for longer gets a new id.
  Where two people's boxes run into each other their tracks are cut and joined again by their looks
  (colours in four bands from head to feet). People dressed alike can still be mixed up there: look
  at the frames where people meet, and use --part T to end every track at time T and start new
  ones ("parted" in the output lists these times).
  The speaker is "the person at the front who stays": the id with the largest sum, over its
  samples, of box height, not counting samples where the head is in the bottom 45% of the picture
  (audience heads in front of the camera). "score" holds that sum in seconds. "still" marks a
  'person' that never moves over --still-minutes or more (a statue, a picture: see mask); it is
  never the speaker.
  "speaker" is one person for the whole recording. When several people speak one after the
  other, "turns" says who is at the front when: per 30 seconds the person with the largest score
  over that half minute and the ones before and after it; neighbouring half minutes with the same
  person are one turn.
  Detections are kept in TRACK.json.dets.jsonl, so a rerun with other settings is quick
  (--redo detects again).

layer
  Cuts the speaker out of VIDEO at its full size and frame rate. Without --track it first tracks
  the people in the chosen part itself. With --track the person cut out is the one at the front
  in that part of the recording (largest score there), who need not be the "speaker" of the whole. The picture is cropped to a fixed window around the
  speaker. Writes:
    OUT.webm   VP9 with an alpha channel (yuva420p) in WebM: plays with transparency in
               Chromium-based browsers (that includes the browser of Quest headsets) and Firefox.
    OUT.mp4    (--packed) H.264, colour in the left half and the matte in the right half, for
               browsers that cannot show WebM transparency (Safari); a shader joins the halves.
    OUT_png/   (--png) the same frames as RGBA PNGs, 000000.png onwards.
    OUT.json   {"video", "codec", "size": [w, h] of the layer, "source", "source_size",
                "crop": [x, y, w, h] window in source pixels, "fps": "num/den", "frames",
                "t_cam0", "t0", "rate", "time": frame n is at t = t0 + rate * n / fps,
                "coordinates", "box": [[x0, y0, x1, y1] or null per frame] (the cut-out's box in
                the source picture, as fractions), "state": [per frame: 1 outline found, 2 outline
                held from the frame before because the detector missed, 0 speaker not in view],
                "mended": [frames where the detector had lost a part, such as an arm, and the outline was made
                from those just before and after],
                "cut_off": [{"first", "last" (frame numbers), "sides": ["bottom" ...]}] where the
                picture's own border cuts the figure, "cut_off_share": {side: share of the frames},
                "front": [{"name", "corners": [[x, y] ...]}] the things given with --front, "hidden": [{"first",
                "last", "by": name, "points": ["left_knee" ...]}] the hips, knees and ankles such a
                thing hides, "before": [{"first", "last", "of": name}] where the speaker stands on the
                camera's side of it (nothing is cut away then), "meets": [{"first", "last", "by", "y": [top,
                bottom]}] where the figure's edge runs along the thing, between these heights of the picture:
                there it hides a part of the speaker (an arm, the jacket), or just touches them, "bright": null or {"file", "gain", "how"}, "outline", "edge", "colour"}
  The outline comes from the person detector, frame by frame; it is rough (it can be off by a
  hundredth of the picture width). --refine sam2 sharpens it with SAM 2 (optional package `sam2`,
  Apache-2.0; about twice the GPU time).
  The work is two passes: outlines (detectors, GPU), then edge, colour and encoding (CPU only).
  --outlines-only stops after the first; the same command without it then finishes and loads no
  detector. That keeps the time on a shared GPU short. Between the passes OUT_work/ holds the
  outlines (one small PNG a frame); it is removed at the end.
  --steady (second pass): where the picture did not change from the frame before to the frame
  after, the outline is the middle one of the three frames' outlines. That takes out an outline
  that jumps for a single frame; what moves keeps its own outline.
  Loose specks of the outline are dropped (pieces under 3% of the largest piece).
  --front NAME=X0,Y0,X1,Y1 (fractions of the picture, can be given several times) names a fixed
  thing that stands between camera and speaker, such as a lectern; more numbers (X,Y,X,Y,X,Y ...)
  are the corners of its outline. Nothing inside that outline is the
  speaker, so dark trousers and a dark lectern are not mixed up, and the JSON says in which frames
  it hides which part of the legs (from the track's body points, so to about half a second). Show
  the thing in front of the layer in the rebuilt room, or say that the legs are hidden there.
  --brighten G writes OUT_bright.mp4 beside the packed copy: dark tones G times as bright (in linear
  light), rolled off so that white stays white. That changes what was recorded, so it is a second
  file, and the JSON gives the gain and the formula. OUT.webm and OUT.mp4 keep the recorded exposure.
  A long stretch is best made in pieces: give each the same window with --crop X,Y,W,H (source
  pixels, even numbers; the default window follows the piece's own speaker) and let each start
  where the one before ended. `join` then puts the pieces together without encoding again (WebM,
  packed copy, brightened copy, JSON); it refuses pieces that do not follow each other to the frame.
  The edge is soft: solid inside, clear outside, graded over a band that follows the picture's own
  edges. Colour in that band is pulled from just inside the figure so the old background does not
  show as a fringe (--no-pull keeps the recorded colour). Nothing else is invented: what the
  camera did not see (the speaker's back, legs behind a lectern) is not there.

Detectors: torchvision Mask R-CNN (outlines) and Keypoint R-CNN (boxes and body points), BSD-3
code, weights trained on COCO. Optional: SAM 2.1 base-plus (Apache-2.0 code and weights).
--weights DIR (or K3D_WEIGHTS) says where the weights are kept.
"""
import argparse, errno, io, json, math, os, queue, re, shutil, subprocess, sys, threading, time
from fractions import Fraction
import numpy as np

KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
             "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle"]
CARRY = ("backpack", "umbrella", "handbag", "tie", "suitcase", "bottle", "wine glass", "cup",
         "cell phone", "book", "remote")
IMAGES = (".jpg", ".jpeg", ".png")
MORE = 3                    # exit status: stopped by --budget, run again to continue
HEAD_LOW = 0.55             # a box whose top is below this is a head at the bottom of the picture
PREROLL = 5.0               # seconds read and thrown away before a place that is seeked to


def die(msg):
    sys.exit("evpeople: " + msg)


def say(*a):
    print(*a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- video in

def probe(path):
    """Size, frame rate and first timestamps of the first video stream."""
    if not os.path.isfile(path):
        die(f"no such file: {path}")
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,field_order,avg_frame_rate,r_frame_rate,start_time,color_space"
                        ":format=start_time,duration", "-of", "json", path], capture_output=True, text=True)
    try:
        j = json.loads(r.stdout)
        s, f = j["streams"][0], j["format"]
    except (ValueError, KeyError, IndexError):
        die(f"no video in {path}: {r.stderr.strip()}")
    rate = s.get("avg_frame_rate")
    if not rate or rate.startswith("0/") or rate.endswith("/0"):
        rate = s.get("r_frame_rate", "30/1")

    def num(v, default=0.0):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default
    fstart = num(f.get("start_time"))
    return {"width": int(s["width"]), "height": int(s["height"]), "rate": Fraction(rate), "fps": float(Fraction(rate)),
            "interlaced": s.get("field_order") in ("tt", "bb", "tb", "bt"),
            "video_start": num(s.get("start_time"), fstart), "format_start": fstart,
            "duration": num(f.get("duration")), "color_space": s.get("color_space")}


def fit_width(info, width):
    w, h = info["width"], info["height"]
    if width and width < w:
        return int(width) // 2 * 2, int(round(h * width / w / 2)) * 2
    return w, h


def frames(path, info=None, every=None, start=None, end=None, width=None, threads=8):
    """Yield (t_cam, rgb) for the frames of a video, in order. t_cam is the frame's own timestamp.
    every: seconds between frames (the first frame, then each first frame at least that much later;
    the same frames come out when reading is restarted at one of them). start, end: timestamps;
    frames from start up to, not including, end. width: scale down to this width.
    (Decoding keyframes only would be much faster, but ffmpeg's -skip_frame nokey gave frames out
    of order on camcorder files and -discard nokey is not honoured for transport streams.)"""
    info = info or probe(path)
    w, h = fit_width(info, width)
    half = 0.5 / info["fps"]
    vf = []
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-nostats", "-copyts", "-threads", str(threads)]
    if info["interlaced"]:
        vf.append("bwdif=mode=send_frame")
    pick = []
    if start is not None and start > info["video_start"] + half:
        # Seeking in camera files (transport streams) can land after the place asked for, and the
        # first frames after a seek may not decode. So seek well before and drop frames by time.
        # igndts: after a seek into frames that come out of order, ffmpeg otherwise stamps every frame
        # with its decoding time (seen on interlaced camcorder files: 2.5 frames late, one seek in four).
        seek = start - info["format_start"] - PREROLL
        cmd += ["-fflags", "+igndts"] + (["-ss", "%.6f" % seek] if seek > 0.1 else [])
        pick.append("gte(t,%.6f)" % (start - half / 2))
    if every and every > 2 * half * 1.01:
        pick.append("(isnan(prev_selected_t)+gte(t-prev_selected_t,%.6f))" % (every - half))
    if pick:
        vf.append("select='%s'" % "*".join(pick))
    mat =":in_color_matrix=bt709" if info["height"] >= 720 and info["color_space"] in (None, "unknown") else ""
    if (w, h) != (info["width"], info["height"]) or mat:
        vf.append("scale=%d:%d:flags=area%s" % (w, h, mat))
    vf.append("showinfo=checksum=0")
    cmd += ["-i", path, "-map", "0:v:0", "-an", "-sn", "-vf", ",".join(vf), "-fps_mode", "passthrough",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    for t, pic in pipe_frames(cmd, w, h, 3, path):
        if start is not None and t < start - half / 2:
            continue
        if end is not None and t >= end - half / 2:
            break
        yield t, pic


def pipe_frames(cmd, w, h, channels, path):
    """Run an ffmpeg command that writes raw pictures to its output and whose last filter is
    showinfo; yield (timestamp, picture). The timestamp is exact: showinfo's whole-number pts
    times the time base it reports (its own pts_time is rounded to six digits)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stamps, tail = queue.Queue(), []

    def drain():
        base = None
        for line in io.TextIOWrapper(proc.stderr, errors="replace"):
            if "showinfo" in line:
                m = re.search(r"config in time_base:\s*(\d+)/(\d+)", line)
                if m:
                    base = Fraction(int(m.group(1)), int(m.group(2)))
                    continue
                m = re.search(r"\bn:\s*\d+\s+pts:\s*(-?\d+)\s", line)
                if m and base is not None:
                    stamps.put(float(int(m.group(1)) * base))
                    continue
            tail.append(line.rstrip())
            del tail[:-8]
        stamps.put(None)
    threading.Thread(target=drain, daemon=True).start()
    size, got_any = w * h * channels, False
    try:
        while True:
            buf = bytearray(size)
            view, got = memoryview(buf), 0
            while got < size:
                k = proc.stdout.readinto(view[got:])
                if not k:
                    break
                got += k
            if got < size:
                break
            t = stamps.get(timeout=120)
            if t is None:
                break
            got_any = True
            yield t, np.frombuffer(buf, np.uint8).reshape(h, w, channels)
        if not got_any and proc.poll() not in (None, 0):
            die(f"cannot read frames from {path}: " + " | ".join(tail[-3:]))
    finally:
        proc.kill()
        proc.wait()


def clock(event, path):
    """(rate, offset, found) for a file from an evsync timeline. The whole recording's clock
    ("in_recording") is used when the timeline has one. Matched by file name, then by name
    without extension (a viewing copy 'x.MTS.mp4' or 'x.mp4' matches 'x.MTS')."""
    if not event:
        return 1.0, 0.0, False
    try:
        with open(event) as f:
            cams = json.load(f).get("cameras", [])
    except (OSError, ValueError) as e:
        die(f"cannot read timeline {event}: {e}")
    base = os.path.basename(path)
    names = [base, os.path.splitext(base)[0]]
    stems = {os.path.splitext(n)[0] for n in names}
    cams = sorted(cams, key=lambda c: c.get("video") is None)          # files with video first
    for exact in (True, False):
        for c in cams:
            cb = os.path.basename(c.get("file", ""))
            if (cb in names) if exact else (os.path.splitext(cb)[0] in stems):
                k = c.get("in_recording") or c.get("sync") or {}
                if "rate" in k and "offset" in k and (c.get("in_recording") or c["sync"].get("ok", True)):
                    return float(k["rate"]), float(k["offset"]), True
    return 1.0, 0.0, False


# ---------------------------------------------------------------- detectors

class TorchDetector:
    """rgb picture -> list of {"label", "score", "box": [x0, y0, x1, y1] in pixels, and
    "mask": uint8 picture 0..255 (kind "mask") or "keypoints": 17 x (x, y, c) (kind "pose")}.
    kind "mask" keeps only people and the labels in `keep`."""

    def __init__(self, kind, keep=CARRY, score=0.2, device=None, weights=None, min_size=800, max_size=1400, half=False):
        try:
            import torch
            from torchvision.models import detection as D
        except ImportError:
            die("the detectors need PyTorch and torchvision: run with a Python that has them "
                "(for example /opt/k3d/venv/bin/python)")
        weights = weights or os.environ.get("K3D_WEIGHTS")
        if weights:
            os.environ["TORCH_HOME"] = weights
        self.torch, self.kind = torch, kind
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = half and self.device.startswith("cuda")
        if kind == "mask":
            w = D.MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
            self.model = D.maskrcnn_resnet50_fpn_v2(weights=w, box_score_thresh=score, min_size=min_size,
                                                    max_size=max_size)
            self.names = w.meta["categories"]
            self.keep = {"person"} | set(keep)
        else:
            w = D.KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
            self.model = D.keypointrcnn_resnet50_fpn(weights=w, box_score_thresh=score, min_size=min_size,
                                                     max_size=max_size)
        self.model.eval().to(self.device)

    def __call__(self, rgb):
        torch = self.torch
        x = torch.from_numpy(np.array(rgb)).to(self.device).permute(2, 0, 1).float().div_(255)
        with torch.inference_mode(), torch.autocast("cuda", torch.float16, enabled=self.half):
            r = self.model([x])[0]
        boxes, scores = r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()
        out = []
        if self.kind == "mask":
            labels = [self.names[i] for i in r["labels"].cpu().numpy()]
            sel = [i for i, l in enumerate(labels) if l in self.keep]
            if sel:
                masks = (r["masks"][sel, 0] * 255).round().to(torch.uint8).cpu().numpy()
                for m, i in zip(masks, sel):
                    out.append({"label": labels[i], "score": float(scores[i]), "box": boxes[i].tolist(), "mask": m})
        else:
            kp = r["keypoints"].cpu().numpy()
            ks = 1.0 / (1.0 + np.exp(-r["keypoints_scores"].cpu().numpy()))
            for i in range(len(boxes)):
                k = np.concatenate([kp[i, :, :2], ks[i][:, None]], 1)
                out.append({"label": "person", "score": float(scores[i]), "box": boxes[i].tolist(), "keypoints": k})
        return out


class Sam2Refiner:
    """Optional: a sharper outline for one figure. Takes the picture, the detector's rough outline
    (prob 0..1) and box, and returns an outline (0 or 1) from SAM 2 (Apache-2.0, package `sam2`),
    prompted with the box and a few points well inside the rough outline. The detector says who
    and roughly where; SAM 2 says where the edge is. Parts deep inside the rough outline are kept
    even when SAM 2 leaves them out, loose specks are dropped."""
    URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt"
    name = "SAM 2"

    def __init__(self, device=None, weights=None, points=6, half=False):
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError:
            die("--refine sam2 needs the sam2 package (pip install sam2) and PyTorch")
        weights = weights or os.environ.get("K3D_WEIGHTS") or os.path.expanduser("~/.cache/k3d")
        ckpt = os.path.join(weights, "sam2", os.path.basename(self.URL))
        if not os.path.exists(ckpt):
            import urllib.request
            os.makedirs(os.path.dirname(ckpt), exist_ok=True)
            say("layer: fetching the SAM 2 weights (320 MB)")
            urllib.request.urlretrieve(self.URL, ckpt + ".part")
            os.replace(ckpt + ".part", ckpt)
        self.torch, self.points = torch, points
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = half and device.startswith("cuda")
        self.pred = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_b+.yaml", ckpt, device=device))
        if device.startswith("cuda") and hasattr(self.pred, "_transforms"):     # scale the picture on the GPU, not the CPU
            self.pred._transforms.to_tensor = lambda im: (torch.from_numpy(np.array(im)).to(device).permute(2, 0, 1).float() / 255)

    def __call__(self, rgb, prob, box):
        from scipy.ndimage import distance_transform_edt, gaussian_filter, label
        whole = np.asarray(prob) > 0.5
        reach = 0.04 * math.hypot(box[2] - box[0], box[3] - box[1])
        ys, xs = np.nonzero(whole.any(1))[0], np.nonzero(whole.any(0))[0]
        if not len(xs):
            return whole.astype(np.float32)
        room = int(reach) + 10                                           # the answer never reaches beyond this window
        y0, x0 = max(0, ys[0] - room), max(0, xs[0] - room)
        win = (slice(y0, ys[-1] + room), slice(x0, xs[-1] + room))
        hard = whole[win]

        def distance(m):                                                 # inside m, to its edge; half size is exact enough
            if min(m.shape) < 200:
                return distance_transform_edt(m)
            return np.repeat(np.repeat(2 * distance_transform_edt(m[::2, ::2]), 2, 0), 2, 1)[:m.shape[0], :m.shape[1]]
        depth = distance(hard)
        if depth.max() < 3:
            return whole.astype(np.float32)
        # points spread over the inner part of the rough outline: deepest first, then each time
        # the inner point furthest from those already chosen
        step = 2 if min(hard.shape) >= 200 else 1
        ys, xs = np.nonzero(depth[::step, ::step] >= max(3.0, 0.3 * depth.max()))
        ys, xs = ys * step, xs * step
        pts = [int(np.argmax(depth[ys, xs]))]
        far = np.full(len(xs), np.inf)
        for _ in range(self.points - 1):
            far = np.minimum(far, np.hypot(xs - xs[pts[-1]], ys - ys[pts[-1]]))
            pts.append(int(np.argmax(far)))
        with self.torch.inference_mode(), self.torch.autocast("cuda", self.torch.float16, enabled=self.half):
            self.pred.set_image(np.ascontiguousarray(rgb))
            logits, _, _ = self.pred.predict(box=np.asarray(box, np.float32),
                                             point_coords=np.array([[x0 + xs[i], y0 + ys[i]] for i in pts], np.float32),
                                             point_labels=np.ones(len(pts), np.int32), multimask_output=True,
                                             return_logits=True)
        # SAM 2 gives three answers (whole, part, smaller part): take the one nearest the rough outline
        logits = [m[win] for m in logits]
        lg = max(logits, key=lambda m: ((m > 0) & hard).sum() / max(1, ((m > 0) | hard).sum()))
        out = np.where(np.abs(lg) > 2.0, lg > 0, hard)             # SAM 2 decides where it is sure
        core = depth > min(reach, 0.5 * depth.max())
        out = (out & (distance(~hard) <= reach)) | core   # and never far from the rough outline
        out = gaussian_filter(out.astype(np.float32), 1.5) > 0.5         # no specks, no ragged edge
        lab, n = label(out)
        if n > 1:                                                        # keep what hangs together with the core
            keep = np.unique(lab[core])
            out = np.isin(lab, keep[keep > 0])
        answer = np.zeros(whole.shape, np.float32)
        answer[win] = out
        return answer


# ---------------------------------------------------------------- masks

def widen(mask, radius):
    """Grow a true/false mask by radius pixels in every direction (round, exact)."""
    mask = np.asarray(mask, bool)
    if radius <= 0 or not mask.any():
        return mask.copy()
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~mask) <= radius


def det_mask(d, shape, level=0.3):
    """True/false outline of one detection (its box when the detector gave no outline)."""
    m = d.get("mask")
    if m is not None:
        return (m >= level * 255) if m.dtype == np.uint8 else (m >= level)
    out = np.zeros(shape, bool)
    x0, y0, x1, y1 = [int(round(v)) for v in d["box"]]
    out[max(y0, 0):y1, max(x0, 0):x1] = True
    return out


def people_mask(dets, shape, radius, score=0.25, carry=CARRY):
    """Everything to hide in one frame: every person, widened, plus carried things that touch a
    widened person, widened too. A thing bigger than every person near it is not carried (a display
    full of text behind the speaker is sometimes taken for a book). Returns (mask, number of persons)."""
    persons = [d for d in dets if d["label"] == "person" and d["score"] >= score]
    out = np.zeros(shape, bool)
    sizes = []
    for d in persons:
        m = det_mask(d, shape)
        sizes.append(int(m.sum()))
        out |= m
    out = widen(out, radius)
    if persons:
        held = np.zeros(shape, bool)
        for d in dets:
            if d["label"] in carry and d["score"] >= score:
                m = det_mask(d, shape)
                x0, y0, x1, y1 = d["box"]
                near = [s for s, p in zip(sizes, persons)
                        if p["box"][0] - radius <= x1 and x0 <= p["box"][2] + radius
                        and p["box"][1] - radius <= y1 and y0 <= p["box"][3] + radius]
                if near and m.sum() <= max(near) and (m & out).any():
                    held |= m
        if held.any():
            out |= widen(held, radius)
    return out, len(persons)


def patient(do):
    """do(), tried again when the system is short of memory for a moment: shared and network folders
    give such errors on a busy machine, and a job of hours should not end for that."""
    for wait in (0.2, 1.0, 3.0, 10.0, None):
        try:
            return do()
        except OSError as e:
            if wait is None or e.errno not in (errno.ENOMEM, errno.EIO, errno.EAGAIN):
                raise
            time.sleep(wait)


def load_grey(path):
    """A picture file as grey values."""
    from PIL import Image

    def read():
        with open(path, "rb") as f:
            return f.read()
    return np.asarray(Image.open(io.BytesIO(patient(read))).convert("L"))


def save_image(path, arr, **kw):
    from PIL import Image
    patient(lambda: Image.fromarray(arr).save(path, **kw))


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def farm(make, work, jobs, workers=1):
    """Do work(state, payload) for every (key, payload) that `jobs` yields; yields (key, result) in
    the order of the jobs. state = make(), called once. With more than one worker the work is done
    by that many forked processes, each with its own make() (its own detector on the GPU): a
    process that waits for a busy CPU leaves the GPU idle, several fill it. To stop early let
    `jobs` end; what was already handed out is still finished and yielded."""
    torch = sys.modules.get("torch")
    if workers > 1 and torch is not None and torch.cuda.is_initialized():
        say("the GPU is already in use by this process: one worker")    # a forked copy could not use it
        workers = 1
    if workers <= 1:
        state = make()
        for key, payload in jobs:
            yield key, work(state, payload)
        return
    import multiprocessing
    ctx = multiprocessing.get_context("fork")
    todo, done = ctx.Queue(), ctx.Queue()
    parent = os.getpid()

    def run():
        try:
            os.environ["OMP_NUM_THREADS"] = "2"
            if "torch" in sys.modules:
                sys.modules["torch"].set_num_threads(2)
            state = make()
            while True:
                try:
                    item = todo.get(timeout=15)
                except queue.Empty:
                    if os.getppid() != parent:              # the parent is gone: do not stay on the GPU
                        break
                    continue
                if item is None:
                    break
                done.put((item[0], work(state, item[2]), None))
        except BaseException as e:                          # tell the parent, whatever it was
            done.put((None, None, f"{type(e).__name__}: {e}"))
    procs = [ctx.Process(target=run, daemon=True) for _ in range(workers)]
    for pr in procs:
        pr.start()
    keys, ready, sent, given = {}, {}, 0, 0

    def take():
        while True:
            try:
                n, res, err = done.get(timeout=5)
            except queue.Empty:
                if not all(pr.is_alive() for pr in procs):
                    die("a worker process ended without a word (out of memory?)")
                continue
            if err:
                die("a worker process failed: " + err)
            ready[n] = res
            return
    try:
        for key, payload in jobs:
            keys[sent] = key
            todo.put((sent, key, payload))
            sent += 1
            while sent - given >= 3 * workers:
                while given not in ready:
                    take()
                yield keys.pop(given), ready.pop(given)
                given += 1
        while given < sent:
            while given not in ready:
                take()
            yield keys.pop(given), ready.pop(given)
            given += 1
    finally:
        for pr in procs:
            todo.put(None)
        for pr in procs:
            pr.join(timeout=20)
            if pr.is_alive():
                pr.terminate()


def maker(detector, workers):
    """What farm() calls for a worker's detector: with one worker the detector itself (loaded once,
    when first used); with more, a fresh one for each process when the detector can be made again."""
    if workers > 1 and hasattr(detector, "make"):
        return detector.make
    return lambda: detector


def claim(folder):
    """Mark a folder as being written by this process. False when another live process has it."""
    path = os.path.join(folder, "busy.pid")
    try:
        with open(path) as f:
            pid = int(f.read().strip())
        if pid != os.getpid() and os.path.exists(f"/proc/{pid}"):
            return False
    except (OSError, ValueError):
        pass
    with open(path, "w") as f:
        f.write(str(os.getpid()))
    return True


def release(folder):
    try:
        os.remove(os.path.join(folder, "busy.pid"))
    except OSError:
        pass


def run_mask(inp, out, *args, **kw):
    """The mask command. Returns True when everything is done, False when the budget ran out (or
    when another run is writing the same folder): run again."""
    os.makedirs(out, exist_ok=True)
    if not claim(out):
        say(f"mask: another run is writing {out}; run again later")
        return False
    try:
        return mask_run(inp, out, *args, **kw)
    finally:
        release(out)


def mask_run(inp, out, detector, fps=2.0, start=None, duration=None, widen_frac=0.012, score=0.25,
             carry=CARRY, colmap=False, save_frames=False, event=None, budget=None, video=None, width=None,
             frames_only=False, workers=1):
    began = time.time()
    if frames_only and not save_frames:
        die("--frames-only needs --save-frames")

    def one(rgb, det=None):
        r = max(1, int(round(widen_frac * rgb.shape[1])))
        m, n = people_mask((det or detector)(rgb), rgb.shape[:2], r, score, carry)
        return (~m if colmap else m).astype(np.uint8) * 255, n, float(m.mean()), r

    if isinstance(inp, str) and os.path.isdir(inp):
        from PIL import Image
        names = sorted(n for n in os.listdir(inp) if n.lower().endswith(IMAGES))
        if not names:
            die(f"no frames (jpg, png) in {inp}")
        def place(n):
            return os.path.join(out, (n if colmap else os.path.splitext(n)[0]) + ".png")
        todo = [n for n in names if not os.path.exists(place(n))]
        handed = [0]

        def jobs():
            for n in todo:
                if budget and handed[0] and time.time() - began > budget:
                    return
                handed[0] += 1
                yield n, n

        def work(det, n):
            m = one(np.asarray(Image.open(os.path.join(inp, n)).convert("RGB")), det)[0]
            save_image(place(n) + ".tmp.png", m)
            os.replace(place(n) + ".tmp.png", place(n))
            return True
        made = sum(1 for _ in farm(maker(detector, workers), work, jobs(), workers))
        if made < len(todo):
            say(f"mask: budget used, {len(names) - len(todo) + made}/{len(names)} frames done")
            return False
        say(f"mask: {len(names)} frames, {time.time() - began:.0f} s")
        return True

    videos = [inp] if isinstance(inp, str) else list(inp)
    infos = [probe(v) for v in videos]
    clocks = [clock(event, v) for v in videos]
    found = all(c[2] for c in clocks)
    if event and not found:
        say("mask: not every file is in the timeline; times are the files' own")
        clocks = [(1.0, 0.0, False)] * len(videos)
    index_path = os.path.join(out, "index.json")
    w, h = fit_width(infos[0], width)
    index = {"version": 1, "tool": "evpeople mask", "sources": [os.path.abspath(v) for v in videos], "size": [w, h],
             "white": "keep" if colmap else "people", "widen_px": max(1, int(round(widen_frac * w))), "fps": fps,
             "time": "event" if found else "file", "clocks": [{"rate": c[0], "offset": c[1]} for c in clocks],
             "start": start, "duration": duration, "files_done": [], "complete": False, "frames": []}
    if os.path.exists(index_path):
        with open(index_path) as f:
            old = json.load(f)
        if all(old.get(k) == index[k] for k in ("sources", "size", "white", "widen_px", "fps", "start", "duration")):
            index["frames"], index["files_done"] = old["frames"], old.get("files_done", [])
            for f in index["frames"]:                       # the timeline may be newer than the masks
                f["t"] = round(clocks[f["file"]][0] * f["t_cam"] + clocks[f["file"]][1], 6)
            if old.get("complete"):
                index["complete"] = True
    n_new = 0
    stopped = False
    if not frames_only:                                     # frames an earlier --frames-only run saved
        from PIL import Image
        todo = [f for f in index["frames"] if f.get("todo")]
        handed = [0]

        def jobs():
            for k, f in enumerate(todo):
                if budget and handed[0] and time.time() - began > budget:
                    return
                handed[0] += 1
                yield k, (f["todo"], f["mask"])

        def work(det, names):
            m, n, area, _ = one(np.asarray(Image.open(os.path.join(out, names[0])).convert("RGB")), det)
            save_image(os.path.join(out, names[1]), m)
            return n, round(area, 4)
        for k, (n, area) in farm(maker(detector, workers), work, jobs(), workers):
            f = todo[k]
            f["people"], f["area"] = n, area
            del f["todo"]
            n_new += 1
            if n_new % 200 == 0:
                write_json(index_path, index)
                say(f"mask: {n_new} masks from saved frames, {(time.time() - began) / n_new:.3f} s a frame")
        stopped = n_new < len(todo)
    for i, (v, info) in enumerate(zip(videos, infos)):
        if stopped:
            break
        if index["complete"] or i in index["files_done"]:
            continue
        stem = os.path.splitext(os.path.basename(v))[0]
        t0 = info["video_start"] + (start or 0.0)
        t1 = t0 + duration if duration else None
        mine = [f["t_cam"] for f in index["frames"] if f["file"] == i]
        for t, rgb in frames(v, info, every=1.0 / fps, start=max(mine) if mine else t0, end=t1, width=width):
            t = round(t, 6)
            if mine and t <= max(mine):
                continue
            if budget and n_new and time.time() - began > budget:
                stopped = True
                break
            name = "%s_%09d" % (stem, int(round(t * 1000)))
            mask_name = name + (".jpg.png" if colmap and save_frames else ".png")
            entry = {"mask": mask_name, "file": i, "t_cam": t, "t": round(clocks[i][0] * t + clocks[i][1], 6),
                     "people": None, "area": None}
            if frames_only:
                entry["todo"] = name + ".jpg"
            else:
                m, entry["people"], area, _ = one(rgb)
                entry["area"] = round(area, 4)
                save_image(os.path.join(out, mask_name), m)
            if save_frames:
                save_image(os.path.join(out, name + ".jpg"), rgb, quality=92)
            index["frames"].append(entry)
            n_new += 1
            if n_new % 200 == 0:
                write_json(index_path, index)
                say(f"mask: file {i + 1}/{len(videos)} at {t - info['video_start']:.0f} s, {len(index['frames'])} masks, "
                    f"{(time.time() - began) / n_new:.3f} s a frame")
        if stopped:
            break
        index["files_done"].append(i)
    else:
        index["complete"] = not any(f.get("todo") for f in index["frames"])
    complete = index["complete"]
    write_json(index_path, index)
    if frames_only and not stopped:
        say(f"mask: {len(index['frames'])} frames saved ({n_new} new) in {time.time() - began:.0f} s; "
            "run again without --frames-only to make their masks")
        return True
    say(f"mask: {len(index['frames'])} masks ({n_new} new) in {time.time() - began:.0f} s"
        + ("" if complete else "; budget used, run again to continue"))
    if complete and video and (n_new or not os.path.exists(video)):
        from PIL import Image
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
                                "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-", "-c:v", "ffv1", video],
                               stdin=subprocess.PIPE)
        for f in index["frames"]:
            enc.stdin.write(np.asarray(Image.open(os.path.join(out, f["mask"])).convert("L")).tobytes())
        enc.stdin.close()
        if enc.wait():
            die(f"could not write {video}")
    return complete


def still_places(boxes, frames, period, min_seconds=600.0, share=0.7, window=0.002, aspect=1.0):
    """Places where something taken for a person never moves: a statue, a doll, a picture.
    boxes: N x 4 as fractions of the picture; frames: the sample number of each; period: seconds
    between samples. A place is reported when boxes of one size, with their centres within about
    `window` of one point (a fraction of the picture width: 2 px at 960), are seen over at least
    min_seconds and in at least `share` of the samples between the first and the last of them.
    People do not pass: a listener in a chair moves more than that within ten minutes. With a
    camera that moves nothing passes either.
    Returns [{"box", "first", "last" (sample numbers), "share", "members": indices into boxes}]."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    fr = np.asarray(frames, int)
    need = max(3, int(math.ceil(share * min_seconds / period)))
    if len(b) < need:
        return []
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2 * aspect
    w, h = b[:, 2] - b[:, 0], (b[:, 3] - b[:, 1]) * aspect
    cells = {}
    for i, key in enumerate(zip(np.round(cx / window).astype(int).tolist(), np.round(cy / window).astype(int).tolist())):
        cells.setdefault(key, []).append(i)

    def around(key):
        return [i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for i in cells.get((key[0] + dx, key[1] + dy), ())]
    free = np.ones(len(b), bool)
    places = []
    for key in sorted(cells, key=lambda k: -len(cells[k])):
        idx = np.array([i for i in around(key) if free[i]], int)
        if len(idx) < need:
            continue
        mw, mh = np.median(w[idx]), np.median(h[idx])
        idx = idx[(np.abs(w[idx] - mw) <= max(0.15 * mw, 2 * window)) & (np.abs(h[idx] - mh) <= max(0.15 * mh, 2 * window))]
        u = np.unique(fr[idx])
        lo, hi = 0, len(u) - 1                  # drop lone sightings at either end until the stretch is filled
        while hi - lo + 1 >= need and hi - lo + 1 < share * (u[hi] - u[lo] + 1):
            if u[lo + 1] - u[lo] >= u[hi] - u[hi - 1]:
                lo += 1
            else:
                hi -= 1
        if hi - lo + 1 < need or (u[hi] - u[lo] + 1) * period < min_seconds:
            continue
        idx = idx[(fr[idx] >= u[lo]) & (fr[idx] <= u[hi])]
        free[idx] = False
        places.append({"box": [round(float(v), 5) for v in np.median(b[idx], 0)], "first": int(u[lo]), "last": int(u[hi]),
                       "share": round((hi - lo + 1) / float(u[hi] - u[lo] + 1), 3), "members": idx.tolist()})
    return places


def spare_still(src, out, min_seconds=600.0, share=0.7):
    """Copy the masks an earlier run made from a video (src, with its index.json) to out, without
    the blobs that never move (still_places): those are things in the room, not people, and the
    room model should keep them. A blob is cleared only when it is such a place by itself; while a
    person stands in front of it the two are one blob, and that stays hidden. Returns the places."""
    from PIL import Image
    from scipy.ndimage import find_objects, label
    began = time.time()
    index_path = os.path.join(src, "index.json")
    if not os.path.exists(index_path):
        die(f"--spare-still needs masks made from a video: no index.json in {src}")
    with open(index_path) as f:
        index = json.load(f)
    if not index.get("complete"):
        die(f"the masks in {src} are not complete yet")
    if os.path.abspath(src) == os.path.abspath(out):
        die("--spare-still writes a second set of masks: give another folder with -o")
    w, h = index["size"]
    inverted = index.get("white") == "keep"

    def read(fr):
        m = np.asarray(Image.open(os.path.join(src, fr["mask"])).convert("L")) > 127
        return ~m if inverted else m
    from concurrent.futures import ThreadPoolExecutor
    boxes, sample = [], []
    with ThreadPoolExecutor(8) as pool:                         # mostly waiting for the disk
        for k, found in enumerate(pool.map(lambda fr: find_objects(label(read(fr))[0]), index["frames"])):
            for sl in found:
                boxes.append([sl[1].start / w, sl[0].start / h, sl[1].stop / w, sl[0].stop / h])
                sample.append(k)
    places = still_places(boxes, sample, 1.0 / index["fps"], min_seconds, share, aspect=h / w)
    clear = {}
    for n, pl in enumerate(places):
        for i in pl["members"]:
            clear.setdefault(sample[i], []).append((n, boxes[i]))
    os.makedirs(out, exist_ok=True)
    counts = [0] * len(places)

    def rewrite(job):
        k, fr = job
        dst = os.path.join(out, fr["mask"])
        if k not in clear:
            shutil.copyfile(os.path.join(src, fr["mask"]), dst)
            return []
        m, cleared = read(fr), []
        lab = label(m)[0]
        for n, bx in clear[k]:
            sl = (slice(int(round(bx[1] * h)), int(round(bx[3] * h))), slice(int(round(bx[0] * w)), int(round(bx[2] * w))))
            ids = np.unique(lab[sl])
            for i in ids[ids > 0]:
                ys, xs = np.nonzero(lab == i)
                if (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) == (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop):
                    m[lab == i] = False
                    cleared.append(n)
        save_image(dst, (~m if inverted else m).astype(np.uint8) * 255)
        fr["area"], fr["spared"] = round(float(m.mean()), 4), len(clear[k])
        return cleared
    with ThreadPoolExecutor(8) as pool:
        for cleared in pool.map(rewrite, enumerate(index["frames"])):
            for n in cleared:
                counts[n] += 1
    index["made_from"] = os.path.abspath(src)
    index["still"] = [{"box": pl["box"], "share": pl["share"], "masks_changed": counts[n],
                       "first": {k: index["frames"][pl["first"]][k] for k in ("file", "t_cam", "t")},
                       "last": {k: index["frames"][pl["last"]][k] for k in ("file", "t_cam", "t")}}
                      for n, pl in enumerate(places)]
    write_json(os.path.join(out, "index.json"), index)
    say(f"mask: {len(index['frames'])} masks copied, {len(places)} never-moving places cleared in {len(clear)} of them, "
        f"{time.time() - began:.0f} s")
    for pl in index["still"]:
        say("mask:   place %s, there in %.0f %% of the samples from t %.0f to %.0f s" % (
            [round(v, 3) for v in pl["box"]], 100 * pl["share"], pl["first"]["t"], pl["last"]["t"]))
    return index["still"]


# ---------------------------------------------------------------- tracks

def iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def inside(a, b):
    """Fraction of box a that lies inside box b."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return 0.0 if ix <= 0 or iy <= 0 or area <= 0 else ix * iy / area


LOOK = {"bands": [0.0, 0.2, 0.45, 0.7, 1.0], "levels": 5}


def look(rgb, box):
    """What a person looks like: coarse colour histograms (5 x 5 x 5, dark tones spread out) of the
    middle of the box in four bands from head to feet, as 500 fractions that add up to 1. Two
    people in dark clothes differ in one band (shirt, trousers) when they do not differ overall."""
    h, w = rgb.shape[:2]
    n, marks = LOOK["levels"], LOOK["bands"]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    xa, xb = int(max(0, x0 + 0.25 * bw)), int(min(w, x1 - 0.25 * bw))
    out = np.zeros((len(marks) - 1, n ** 3), np.float32)
    for k in range(len(marks) - 1):
        ya, yb = int(max(0, y0 + marks[k] * bh)), int(min(h, y0 + marks[k + 1] * bh))
        if xb > xa and yb > ya:
            p = rgb[ya:yb, xa:xb].reshape(-1, 3).astype(np.float32)
            q = np.minimum((np.sqrt(p / 256.0) * n).astype(np.int32), n - 1)
            hist = np.bincount(q[:, 0] * n * n + q[:, 1] * n + q[:, 2], minlength=n ** 3)
            out[k] = hist / float(len(q)) / (len(marks) - 1)
    return out.ravel()


def pack_look(v):
    """The look as it is kept in the detections file: [[places that are not 0], [their values]]."""
    at = np.flatnonzero(np.round(v, 3))
    return [at.tolist(), [round(float(v[i]), 3) for i in at]]


def unpack_look(h):
    v = np.zeros((len(LOOK["bands"]) - 1) * LOOK["levels"] ** 3, np.float32)
    v[h[0]] = h[1]
    return v


def look_apart(a, b):
    """0 when two looks are the same, 1 when they share nothing."""
    return 1.0 - float(np.minimum(a, b).sum())


def drop_doubles(dets):
    """Remove second boxes on part of one body: a box mostly inside a stronger one (half inside is
    enough when the detector is much less sure of it), and not small beside it: a small box inside a
    big one is another person's head in front."""
    keep = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        a = d["box"]
        area = (a[2] - a[0]) * (a[3] - a[1])
        for e in keep:
            b = e["box"]
            most = 0.5 if d["score"] < 0.5 * e["score"] else 0.8
            if iou(a, b) > 0.7 or (inside(a, b) > most and area > 0.15 * (b[2] - b[0]) * (b[3] - b[1])):
                break
        else:
            keep.append(d)
    return keep


def link(samples, gap=2.0, score_new=0.5, aspect=1.0):
    """Join detections from frame to frame. samples: [(t, [det ...])] in time order, boxes as
    fractions of the picture. Returns pieces: lists of (t, det). A piece ends when its person is
    not found for more than gap seconds. When someone moves fast the detector may give a weak second
    box where they just were: of two boxes that fit, the one it is surer of counts for more."""
    from scipy.optimize import linear_sum_assignment
    pieces, live = [], []
    for t, dets in samples:
        dets = drop_doubles(dets)
        live = [k for k in live if t - k["t"] <= gap]
        used = set()
        if live and dets:
            cost = np.full((len(live), len(dets)), 9.0)
            for i, k in enumerate(live):
                a = k["box"]
                for j, d in enumerate(dets):
                    b = d["box"]
                    o = iou(a, b)
                    apart = 0.5 * look_apart(k["look"], d["look"])
                    if apart > 0.375:                            # looks nothing like this person
                        continue
                    apart += 0.5 * (1.0 - min(d["score"], 1.0))
                    if o >= 0.1:
                        cost[i, j] = 1.0 - o + apart
                    else:
                        dist = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2 * aspect)
                        size = math.hypot(a[2] - a[0], (a[3] - a[1]) * aspect)
                        if dist < 0.5 * size:
                            cost[i, j] = 1.2 + dist / size + apart
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 9.0:
                    k, d = live[i], dets[j]
                    k["items"].append((t, d))
                    k["t"], k["box"] = t, d["box"]
                    k["look"] = 0.9 * k["look"] + 0.1 * np.asarray(d["look"])
                    used.add(j)
        for j, d in enumerate(dets):
            if j not in used and d["score"] >= score_new:
                k = {"t": t, "box": d["box"], "look": np.asarray(d["look"], float), "items": [(t, d)]}
                live.append(k)
                pieces.append(k)
    return [k["items"] for k in pieces]


def seen_double(a, b, limit):
    """Is piece b the same body as piece a, found twice for a moment? True when b starts up to limit
    seconds before a ends, does not end before it, and their boxes lie on each other in every sample both
    have (each time one of the two boxes is at least half inside the other)."""
    if not (a[0][0] < b[0][0] <= a[-1][0] <= b[-1][0]) or a[-1][0] - b[0][0] > limit:
        return False
    at = {t: d["box"] for t, d in a}
    both = [(at[t], d["box"]) for t, d in b if t in at] or [(a[-1][1]["box"], b[0][1]["box"])]
    return all(max(inside(x, y), inside(y, x)) >= 0.5 for x, y in both)


def drop_echoes(pieces, most=2):
    """Leave out pieces of one or two samples that lie on a longer piece at the same time: a second
    box on one body, not a person."""
    at = {}
    for i, p in enumerate(pieces):
        if len(p) > most:
            for t, d in p:
                at.setdefault(t, []).append(d["box"])
    return [p for p in pieces if len(p) > most or not all(
        any(max(inside(d["box"], b), inside(b, d["box"])) >= 0.5 for b in at.get(t, ())) for t, d in p)]


def part_at_meetings(pieces, apart_s=2.0, join_s=2.0, touch=0.1):
    """Cut pieces where two people meet. When two boxes of about one size run into each other, the
    linking can go on with the wrong one. Both pieces are cut at the moment the boxes lie on each
    other most; stitch() then decides by the looks who went on where. It counts as a meeting of two
    people when they were seen apart for apart_s seconds right before or after (one body found twice
    never is). Samples within a meeting are marked ("met"): there the look is a mixture.
    Returns the pieces, and for each the number of the piece it was cut from."""
    spans = [(p[0][0], p[-1][0], float(np.median([d["box"][3] - d["box"][1] for _, d in p]))) for p in pieces]
    at = [None] * len(pieces)
    cuts = [set() for _ in pieces]
    order = sorted(range(len(pieces)), key=lambda i: spans[i][0])
    for n, i in enumerate(order):
        for j in order[n + 1:]:
            if spans[j][0] > spans[i][1]:
                break
            if abs(math.log(max(spans[i][2], 1e-6) / max(spans[j][2], 1e-6))) > 0.7:
                continue
            for k in (i, j):
                if at[k] is None:
                    at[k] = dict(pieces[k])
            shared = [t for t, _ in pieces[j] if t in at[i]] if len(pieces[j]) < len(pieces[i]) else [t for t, _ in pieces[i] if t in at[j]]
            on = []
            for t in shared:
                a, b = at[i][t]["box"], at[j][t]["box"]
                on.append(max(inside(a, b), inside(b, a)))
            k = 0
            while k < len(shared):
                if on[k] <= touch:
                    k += 1
                    continue
                e = k                                           # one meeting: shared[k] .. shared[e]
                while True:
                    f = next((m for m in range(e + 1, len(shared)) if shared[m] - shared[e] <= join_s and on[m] > touch), None)
                    if f is None:
                        break
                    e = f
                before = [t for t, o in zip(shared[:k], on[:k]) if t >= shared[k] - 2 * apart_s and o <= touch]
                after = [t for t, o in zip(shared[e + 1:], on[e + 1:]) if t <= shared[e] + 2 * apart_s and o <= touch]
                if any(len(x) > 1 and x[-1] - x[0] >= apart_s for x in (before, after)):
                    best = shared[max(range(k, e + 1), key=lambda m: on[m])]
                    for p in (i, j):
                        cuts[p].add(best)
                        for t in shared[k:e + 1]:
                            at[p][t]["met"] = True
                k = e + 1
    out, origin = [], []
    for i, p in enumerate(pieces):
        rest = p
        for c in sorted(cuts[i]):
            head, rest = [it for it in rest if it[0] <= c], [it for it in rest if it[0] > c]
            if head:
                out.append(head)
                origin.append(i)
        if rest:
            out.append(rest)
            origin.append(i)
    return out, origin


def stitch(pieces, max_gap=20.0, aspect=1.0, max_apart=0.45, double=3.0, origin=None, part=()):
    """Join pieces that are one person seen again after a gap: the later piece starts within
    max_gap seconds of the earlier one's end, looks the same, is about the same size, and is no
    further away than a person could have moved. Pieces that overlap in time are two people, unless
    it is one body found twice for a moment (seen_double, up to `double` seconds). Pieces cut at a
    meeting (origin: see part_at_meetings) are joined by their looks above all; when no look fits,
    the two halves of one piece go back together. Nothing is joined across the times in `part`.
    Best matches first; a piece gets at most one continuation. Returns a list of people, each a
    list of pieces in time order."""
    def mean_look(part):
        clear = [d["look"] for _, d in part if not d.get("met")]
        return np.mean(clear[:20] if len(clear) >= 3 else [d["look"] for _, d in part[:5]], 0)
    looks = [(mean_look(p), mean_look(p[::-1])) for p in pieces]
    e = [(np.median([d["box"] for _, d in p[:5]], 0), np.median([d["box"] for _, d in p[-5:]], 0)) for p in pieces]
    cands = []
    for i, a in enumerate(pieces):
        for j, b in enumerate(pieces):
            g = b[0][0] - a[-1][0]
            if i == j or g > max_gap:
                continue
            if any(a[0][0] < t <= b[-1][0] and a[-1][0] < t for t in part):
                continue
            twice = g <= 0 and seen_double(a, b, double)
            if g <= 0 and not twice:
                continue
            g = max(g, 0.0)
            apart = look_apart(looks[i][1], looks[j][0])
            ba, bb = e[i][1], e[j][0]
            size = math.log(max(bb[3] - bb[1], 1e-6) / max(ba[3] - ba[1], 1e-6))
            dist = min(math.hypot((p[0] + p[2] - q[0] - q[2]) / 2, (p[1] + p[3] - q[1] - q[3]) / 2 * aspect)
                       for p, q in ((ba, bb), (a[-1][1]["box"], b[0][1]["box"])))
            reach = 0.1 + 0.3 * g
            met = g <= double and a[-1][1].get("met") and (b[0][1].get("met") or b[0][0] - a[-1][0] <= double)
            halves = origin is not None and origin[i] == origin[j] and g <= double
            if met:                                             # boxes at a meeting are half hidden: looks decide
                reach, size = 0.3, 0.3 * size
            if apart > max_apart or abs(size) > 0.5 or (dist > reach and not twice):
                if halves:
                    cands.append((2.0 + apart, i, j))
                continue
            cands.append((apart + (0.1 if met or twice else 0.3) * min(dist / reach, 1.0) + 0.2 * abs(size)
                          + 0.01 * g + (0.1 if g > 1.5 else 0.0) + (0.1 if len(b) < 3 else 0.0), i, j))      # who goes on at once comes first
    nxt, prev = {}, {}
    for _, i, j in sorted(cands):
        if i not in nxt and j not in prev:
            nxt[i], prev[j] = j, i
    people = []
    for i in range(len(pieces)):
        if i not in prev:
            chain, k = [pieces[i]], i
            while k in nxt:
                if origin is not None and origin[k] == origin[nxt[k]]:      # never really apart: one piece again
                    chain[-1] = chain[-1] + pieces[nxt[k]]
                else:
                    chain.append(pieces[nxt[k]])
                k = nxt[k]
            people.append(chain)
    return people


def speaker_score(boxes, period):
    """Seconds in view weighted by box height, leaving out heads at the bottom of the picture."""
    return period * float(sum(b[3] - b[1] for b in boxes if b[1] < HEAD_LOW))


def build_people(samples, period, gap=2.0, stitch_gap=20.0, min_seconds=1.0, score_new=0.5, aspect=1.0,
                 still_seconds=600.0, part=()):
    """samples -> people, each {"pieces", "items": [(t, det)], "seconds", "height", "score", "still"},
    ordered by first appearance, and the index of the speaker (or None). "still" marks what never
    moves (still_places); such a thing is not the speaker."""
    people = []
    pieces, origin = part_at_meetings(drop_echoes(link(samples, gap, score_new, aspect)))
    for t0 in sorted(part):                                     # set by hand: nobody is followed across t0
        halves = [(h, o) for p, o in zip(pieces, origin)
                  for h in ([it for it in p if it[0] < t0], [it for it in p if it[0] >= t0]) if h]
        pieces, origin = [h for h, _ in halves], [o for _, o in halves]
    for chain in stitch(pieces, stitch_gap, aspect, origin=origin, part=part):
        best_at = {}                                            # one box a sample, where pieces overlap
        for t, d in (it for p in chain for it in p):
            if t not in best_at or d["score"] > best_at[t]["score"]:
                best_at[t] = d
        items = sorted(best_at.items(), key=lambda it: it[0])
        if len(items) * period < min_seconds or len(items) < 3:
            continue
        boxes = [d["box"] for _, d in items]
        people.append({"pieces": len(chain), "items": items, "seconds": len(items) * period,
                       "height": float(np.median([b[3] - b[1] for b in boxes])),
                       "score": speaker_score(boxes, period)})
    people.sort(key=lambda p: p["items"][0][0])
    t0 = min((p["items"][0][0] for p in people), default=0.0)
    every = [(i, t, d["box"]) for i, p in enumerate(people) for t, d in p["items"]]
    member = np.zeros(len(every), bool)
    for pl in still_places([b for _, _, b in every], [int(round((t - t0) / period)) for _, t, _ in every], period,
                           still_seconds, aspect=aspect):
        member[pl["members"]] = True
    owner = np.array([i for i, _, _ in every], int)
    for i, p in enumerate(people):
        p["still"] = bool(member[owner == i].mean() >= 0.8)
    best = max((i for i in range(len(people)) if not people[i]["still"]), key=lambda i: people[i]["score"], default=None)
    if best is not None and people[best]["score"] <= 0:
        best = None
    return people, best


def turns(people, period, step=30.0):
    """Who is at the front when: [(index into people, first, last)] in time order. Time is cut
    into steps; in each the front person is the one with the largest speaker score over that step
    and its two neighbours (so a short absence does not end a turn), if it is there for at least a
    quarter of the step. Steps next to each other with the same person are one turn; first and
    last are that person's first and last sample in it. Things that never move take no turn."""
    rows = [(i, t, d["box"]) for i, p in enumerate(people) if not p["still"] for t, d in p["items"]]
    if not rows:
        return []
    t0 = min(t for _, t, _ in rows)
    n = int((max(t for _, t, _ in rows) - t0) // step) + 1
    score = np.zeros((len(people), n))
    there = np.zeros((len(people), n))
    for i, t, b in rows:
        k = int((t - t0) // step)
        there[i, k] += period
        if b[1] < HEAD_LOW:
            score[i, k] += period * (b[3] - b[1])
    wide = score.copy()
    wide[:, 1:] += score[:, :-1]
    wide[:, :-1] += score[:, 1:]
    out = []
    for k in range(n):
        i = int(np.argmax(wide[:, k]))
        if score[i, k] <= 0 or there[i, k] < step / 4:
            continue
        ts = [t for j, t, _ in rows if j == i and t0 + k * step <= t < t0 + (k + 1) * step]
        if out and out[-1][0] == i and out[-1][3] == k - 1:
            out[-1] = (i, out[-1][1], max(ts), k)
        else:
            out.append((i, min(ts), max(ts), k))
    return [(i, a, b) for i, a, b, _ in out]


def collect(videos, detector, fps, width, cache, budget=None, redo=False, start=None, duration=None, workers=1):
    """Detections for every sampled frame of the files of one recording, kept in `cache` (one JSON
    line per frame) so the work can be stopped and continued. Returns (header, samples, complete);
    samples are (file index, t_cam, [det ...]) with boxes and keypoints as fractions."""
    began = time.time()
    saved = None
    if len(videos) == 1 and os.path.isdir(videos[0]):               # a mask folder made with --save-frames
        try:
            with open(os.path.join(videos[0], "index.json")) as f:
                saved = json.load(f)
        except (OSError, ValueError) as e:
            die(f"{videos[0]} is a folder without a readable index.json: {e}")
        folder, videos = videos[0], saved["sources"]
        fps, (w, h) = saved["fps"], saved["size"]
        source_size = list(saved.get("source_size") or
                           ((lambda i: [i["width"], i["height"]])(probe(videos[0])) if os.path.isfile(videos[0]) else (w, h)))
        infos = [None] * len(videos)
        if not saved.get("complete") and len(saved.get("files_done", [])) < len(videos):
            die(f"the frames in {folder} are not all saved yet")    # the masks themselves are not needed
    else:
        infos = [probe(v) for v in videos]
        w, h = fit_width(infos[0], width)
        source_size = [infos[0]["width"], infos[0]["height"]]
    head = {"videos": [os.path.abspath(v) for v in videos], "fps": fps, "size": [w, h],
            "source_size": source_size, "start": start, "duration": duration, "look": LOOK}
    rows, complete_files = [], set()
    if cache and os.path.exists(cache) and not redo:
        with open(cache) as f:
            lines = f.read().splitlines()
        try:
            if lines and json.loads(lines[0]) == head:
                for line in lines[1:]:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        break                               # a line cut short by a stop
                    if "end" in r:
                        complete_files.add(r["end"])
                    else:
                        rows.append(r)
        except ValueError:
            pass
    out = open(cache, "w") if cache else None
    if out:
        out.write(json.dumps(head) + "\n")
        for r in rows:
            out.write(json.dumps(r) + "\n")
        for i in sorted(complete_files):
            out.write(json.dumps({"end": i}) + "\n")
        out.flush()
    complete, n_new = True, 0
    for i, (v, info) in enumerate(zip(videos, infos)):
        if i in complete_files or not complete:
            continue
        mine = [r["t"] for r in rows if r["f"] == i]
        if saved:
            from PIL import Image
            source = ((f["t_cam"], np.asarray(Image.open(os.path.join(folder, os.path.splitext(
                f["mask"][:-4] if f["mask"].endswith(".jpg.png") else f["mask"])[0] + ".jpg")).convert("RGB")))
                      for f in saved["frames"] if f["file"] == i and not (mine and f["t_cam"] <= max(mine)))
        else:
            t0 = info["video_start"] + (start or 0.0)
            t1 = t0 + duration if duration else None
            source = frames(v, info, every=1.0 / fps, start=max(mine) if mine else t0, end=t1, width=width)
        handed, cut = [0], [False]

        def jobs():
            for t, rgb in source:
                t = round(t, 6)
                if mine and t <= max(mine):
                    continue
                if budget and (n_new or handed[0]) and time.time() - began > budget:
                    cut[0] = True
                    return
                handed[0] += 1
                yield t, rgb

        def work(det, rgb):
            dets = []
            for d in det(rgb):
                if d["label"] != "person":
                    continue
                b = d["box"]
                r = {"b": [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)],
                     "s": round(d["score"], 3), "h": pack_look(look(rgb, b))}
                k = d.get("keypoints")
                if k is not None:
                    r["k"] = [[round(float(x) / w, 4), round(float(y) / h, 4), round(float(c), 2)] for x, y, c in k]
                dets.append(r)
            return dets
        for t, dets in farm(maker(detector, workers), work, jobs(), workers):
            row = {"f": i, "t": t, "d": dets}
            rows.append(row)
            n_new += 1
            if out:
                out.write(json.dumps(row) + "\n")
                if n_new % 500 == 0:
                    out.flush()
                    say(f"track: file {i + 1}/{len(videos)}, {len(rows)} frames, {(time.time() - began) / n_new:.3f} s a frame")
        if cut[0]:
            complete = False
        else:
            complete_files.add(i)
            if out:
                out.write(json.dumps({"end": i}) + "\n")
    if out:
        out.close()
    rows.sort(key=lambda r: (r["f"], r["t"]))
    samples = [(r["f"], r["t"], [{"box": d["b"], "score": d["s"], "look": unpack_look(d["h"]), "keypoints": d.get("k")}
                                 for d in r["d"]]) for r in rows]
    return head, samples, complete


def run_track(videos, out, detector, event=None, fps=5.0, width=960, budget=None, redo=False, gap=2.0,
              stitch_gap=20.0, min_seconds=1.0, score_new=0.5, start=None, duration=None, cache=True,
              still_seconds=600.0, workers=1, part=()):
    """The track command. Returns the track (a dict, also written to `out`), or None when the
    budget ran out before all frames were seen."""
    head, samples, complete = collect(videos, detector, fps, width, out + ".dets.jsonl" if cache and out else None,
                                      budget, redo, start, duration, workers)
    videos, fps = head["videos"], head["fps"]
    if not complete:
        say(f"track: budget used after {len(samples)} frames; run again to continue")
        return None
    clocks = [clock(event, v) for v in videos]
    if event and not all(c[2] for c in clocks):
        say("track: not every file is in the timeline; times are the files' own")
        clocks = [(1.0, 0.0, False)] * len(videos)
    timed = [(clocks[f][0] * t + clocks[f][1], dets, f, t) for f, t, dets in samples]
    for te, dets, f, t in timed:
        for d in dets:
            d["f"], d["t_cam"] = f, t
    timed.sort(key=lambda s: s[0])
    w, h = head["size"]
    people, best = build_people([(te, dets) for te, dets, _, _ in timed], 1.0 / fps, gap, stitch_gap, min_seconds,
                                score_new, aspect=h / w, still_seconds=still_seconds, part=part)
    files = []
    for i, v in enumerate(videos):
        ts = [t for f, t, _ in samples if f == i]
        files.append({"file": os.path.abspath(v), "rate": clocks[i][0], "offset": clocks[i][1],
                      "t_cam_first": min(ts) if ts else None, "t_cam_last": max(ts) if ts else None})
    track = {"version": 1, "tool": "evpeople track", "time": "event" if clocks and clocks[0][2] else "file",
             "timeline": os.path.abspath(event) if event else None, "files": files,
             "source_size": head["source_size"], "frame_size": head["size"], "fps": fps,
             "coordinates": "x and y are fractions of the picture width and height, origin top left",
             "keypoint_names": KEYPOINTS, "parted": sorted(part), "speaker": None if best is None else "p%d" % (best + 1),
             "turns": [{"id": "p%d" % (i + 1), "first": round(a, 4), "last": round(b, 4)}
                       for i, a, b in turns(people, 1.0 / fps)], "people": []}
    for i, p in enumerate(people):
        it = p["items"]
        track["people"].append({
            "id": "p%d" % (i + 1), "speaker": i == best, "still": p["still"],
            "first": round(it[0][0], 4), "last": round(it[-1][0], 4),
            "seconds": round(p["seconds"], 2), "height": round(p["height"], 4), "score": round(p["score"], 2),
            "pieces": p["pieces"], "t": [round(t, 4) for t, _ in it], "t_cam": [d["t_cam"] for _, d in it],
            "file": [d["f"] for _, d in it], "box": [d["box"] for _, d in it], "conf": [d["score"] for _, d in it],
            "keypoints": [d["keypoints"] for _, d in it]})
    if out:
        write_json(out, track)
    say(f"track: {len(samples)} frames, {len(people)} people ({sum(p['still'] for p in people)} of them never move), "
        f"speaker {track['speaker']}, {len(track['turns'])} turns at the front")
    return track


# ---------------------------------------------------------------- layer

def blur(a, r):
    """Smooth a picture (2 or 3 axes, the last being colour) over about r pixels; cheap at any r."""
    from scipy.ndimage import uniform_filter
    k = 2 * max(1, int(round(r / 2))) + 1
    size = (k, k) if a.ndim == 2 else (k, k, 1)
    return uniform_filter(uniform_filter(a, size, mode="nearest"), size, mode="nearest")


def window(mask, pad, shape):
    """Slices of the smallest window holding the true part of mask, padded."""
    ys, xs = np.nonzero(mask)
    pad = int(math.ceil(pad))
    return (slice(max(0, ys.min() - pad), min(shape[0], ys.max() + pad + 1)),
            slice(max(0, xs.min() - pad), min(shape[1], xs.max() + pad + 1)))


def soft_edge(prob, rgb, band, near=None):
    """Alpha (0..1) from a rough outline (prob 0..1; the outline is where it crosses 0.5).
    Pixels more than `band` inside the outline are solid, more than `band` outside are clear.
    In the band between, each pixel is placed by its colour between the colour of the figure
    nearby and the colour of the background nearby, so the edge goes where the picture has it.
    Where figure and background look alike there, the rough outline is kept, softened over a
    few pixels. near: for an outline that is sharp already; the picture then moves the edge by no more
    than about this many pixels, and thin things behind the figure (a chair leg, the slits of a
    vent) that have its colour do not stick to it."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter
    prob = np.asarray(prob, np.float32)
    alpha = np.zeros(prob.shape, np.float32)
    if not (prob > 0.5).any():
        return alpha
    r = max(1.0, float(band))
    win = window(prob > 0.5, 4 * r + 2, prob.shape)
    hard = prob[win] > 0.5
    din, dout = distance_transform_edt(hard), distance_transform_edt(~hard)
    sure_f, sure_b = din > r, dout > r
    a = np.clip(0.5 + (din - dout) / 3.0, 0, 1).astype(np.float32)           # the outline, softened
    if sure_f.any() and sure_b.any():
        c = gaussian_filter(np.sqrt(np.asarray(rgb[win], np.float32) / 255.0), (0.8, 0.8, 0))   # lift dark tones
        f, b = sure_f.astype(np.float32), sure_b.astype(np.float32)
        reach = 3 * r                                                        # across the band from either side
        kf, kb = blur(f, reach), blur(b, reach)
        fg = blur(c * f[..., None], reach) / np.maximum(kf, 1e-4)[..., None]
        bg = blur(c * b[..., None], reach) / np.maximum(kb, 1e-4)[..., None]
        d = fg - bg
        dd = (d * d).sum(2)
        by_colour = np.clip(((c - bg) * d).sum(2) / np.maximum(dd, 1e-6), 0, 1)
        # trust the colour only where figure and background clearly differ (dark on dark is noise)
        trust = blur(np.clip((dd - 0.02) / 0.08, 0, 1) * (kf > 0.02) * (kb > 0.02), 2)
        a = trust * by_colour + (1 - trust) * a
        if near is not None:
            a = np.clip(median_filter(a, 5), np.clip((din - near) / 1.5, 0, 1), np.clip(1 - (dout - near) / 1.5, 0, 1))
        a = gaussian_filter(a, 0.7)
    a[sure_f], a[sure_b] = 1.0, 0.0
    alpha[win] = a
    return alpha


def pull_colour(rgb, alpha, radius):
    """Colour for the soft edge and just outside it, taken from the solid part of the figure, so
    the background the speaker stood against does not show as a fringe. Solid pixels are untouched;
    far outside the figure the colour is black (and fully transparent)."""
    out = np.zeros(rgb.shape, np.uint8)
    if not (alpha > 0).any():
        return out
    win = window(alpha > 0, 2 * radius + 2, alpha.shape)
    c, a = np.asarray(rgb[win], np.float32), alpha[win]
    solid = (a > 0.9).astype(np.float32)
    k = blur(solid, radius)
    fg = blur(c * solid[..., None], radius) / np.maximum(k, 1e-4)[..., None]
    fg[k < 1e-3] = 0
    u = np.clip((0.9 - a) / 0.3, 0, 1)[..., None]
    out[win] = np.clip((1 - u) * c + u * fg, 0, 255).astype(np.uint8)
    return out


def to_border(prob, crop, size, n):
    """A person cut off by the picture's own border has a straight cut there: within n pixels of
    such a border the outline is made what it is n pixels inside (detectors are ragged at the
    border). prob is the outline in the window crop = [x, y, w, h] of a picture of size = (W, H)."""
    (cx, cy, cw, ch), (W, H) = crop, size
    n = int(n)
    if n < 1 or cw <= 2 * n or ch <= 2 * n:
        return prob
    prob = prob.copy()
    if cx <= 0:
        prob[:, :n] = prob[:, n:n + 1]
    if cx + cw >= W:
        prob[:, -n:] = prob[:, -n - 1:-n]
    if cy <= 0:
        prob[:n] = prob[n:n + 1]
    if cy + ch >= H:
        prob[-n:] = prob[-n - 1:-n]
    return prob


def box_at(ts, boxes, t, reach=1.0):
    """The box at time t from samples (ts sorted): between two samples no more than 2 * reach apart
    it is interpolated; next to one sample within reach it is that sample; otherwise None."""
    if not len(ts):
        return None
    i = int(np.searchsorted(ts, t))
    lo = i - 1 if i > 0 else None
    hi = i if i < len(ts) else None
    if lo is not None and hi is not None and ts[hi] - ts[lo] <= 2 * reach:
        u = (t - ts[lo]) / max(ts[hi] - ts[lo], 1e-9)
        return [(1 - u) * a + u * b for a, b in zip(boxes[lo], boxes[hi])]
    for k in (lo, hi):
        if k is not None and abs(ts[k] - t) <= reach:
            return list(boxes[k])
    return None


BRIGHT = ("x = gain * (v / 255) ^ 2.2; y = x * (1 + x / gain^2) / (1 + x); v' = 255 * y ^ (1 / 2.2), "
          "for v = red, green, blue; the matte is the same")


def encode_layer(png_dir, rate, n, out, crf=24, packed=None, threads=8, bright=None, gain=1.0):
    """RGBA PNGs 000000.png .. -> the packed MP4 when asked, `bright`, a second packed MP4 with the
    colours lifted by `gain` (formula: BRIGHT), and the WebM `out` (VP9 with alpha), if not None."""
    src = ["-framerate", f"{rate.numerator}/{rate.denominator}", "-start_number", "0",
           "-i", os.path.join(png_dir, "%06d.png"), "-frames:v", str(n)]
    tags = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    x = f"{gain}*pow(val/255\\,2.2)"
    lift = f"lutrgb=r='L':g='L':b='L',".replace("L", f"255*pow(({x})*(1+({x})/{gain * gain})/(1+{x})\\,1/2.2)")
    for path, curve in ((packed, ""), (bright, lift)):
        if not path:
            continue
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y"] + src +
                           ["-filter_complex", f"[0:v]split[a][b];[a]format=rgb24,{curve}format=rgb24[c];[b]alphaextract,format=rgb24[m];"
                            "[c][m]hstack,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                            "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-g", "60",
                            "-threads", str(threads)] + tags + ["-movflags", "+faststart", path],
                           capture_output=True, text=True)
        if r.returncode:
            die("could not write the packed MP4 layer: " + r.stderr.strip()[-400:])
    if not out:
        return
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y"] + src +
                       ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuva420p",
                        "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(crf), "-row-mt", "1", "-tile-columns", "2", "-cpu-used", "4",
                        "-auto-alt-ref", "0", "-g", "60", "-threads", str(threads)] + tags +
                       ["-metadata:s:v:0", "alpha_mode=1", out], capture_output=True, text=True)
    if r.returncode:
        die("could not write the WebM layer: " + r.stderr.strip()[-400:])


def read_layer(path):
    """Read a WebM layer back with its transparency: yields (t, rgba). Used to check a layer."""
    info = probe(path)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-nostats", "-copyts", "-c:v", "libvpx-vp9",
           "-i", path, "-vf", "scale=in_color_matrix=bt709,format=rgba,showinfo=checksum=0", "-fps_mode",
           "passthrough", "-pix_fmt", "rgba", "-f", "rawvideo", "-"]
    return pipe_frames(cmd, info["width"], info["height"], 4, path)


def steady_outline(prob, before, after, view, view_before, view_after, level=4.0):
    """An outline (0..1) steadied with the outlines of the frame before and the frame after: per
    pixel the middle value of the three, but only where the picture itself did not change between
    the three frames. An outline that jumps for one frame while nothing moves is put back; what
    moves (a hand, the whole speaker) keeps this frame's own outline, so nothing lags behind.
    level: the change of the smoothed brightness (0..255) that counts as movement."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    def grey(v):
        return gaussian_filter(np.asarray(v, np.float32).mean(2), 2.0)
    g = grey(view)
    change = np.maximum(np.abs(g - grey(view_before)), np.abs(g - grey(view_after)))
    still = maximum_filter(change, 9) < level
    mid = np.maximum(np.minimum(prob, before), np.minimum(np.maximum(prob, before), after))
    return np.where(still, mid, prob)


def tidy(prob, keep=0.03):
    """An outline without its loose specks: of the separate pieces only those at least `keep`
    times as large as the largest stay (a hand that reaches into the picture stays, a few stray
    pixels at the picture's border do not). Gaps inside the figure are left as they are: the
    room shows through between an arm and the body."""
    from scipy.ndimage import label
    lab, n = label(prob > 0.5)
    if n < 2:
        return prob
    sizes = np.bincount(lab.ravel())[1:]
    small = np.flatnonzero(sizes < keep * sizes.max()) + 1
    if not len(small):
        return prob
    out = prob.copy()
    out[np.isin(lab, small)] = 0
    return out


def front_mask(front, crop, size):
    """True where a thing of `front` ([(name, corners)], see corners) covers the window crop."""
    (cx, cy, cw, ch), (W, H) = crop, size
    x, y = np.meshgrid((np.arange(cx, cx + cw) + 0.5) / W, (np.arange(cy, cy + ch) + 0.5) / H)
    m = np.zeros((ch, cw), bool)
    for _, c in front:
        m |= within(c, x, y)
    return m


def within(c, x, y):
    """Are the points x, y (numbers or arrays) inside the outline with these corners?"""
    r = np.zeros(np.shape(x), bool)
    for (x0, y0), (x1, y1) in zip(c, list(c[1:]) + [c[0]]):
        if y0 != y1:
            r ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return r


def corners(numbers):
    """The outline of a thing from its numbers: X0,Y0,X1,Y1 is a box, more are corners X,Y,X,Y ..."""
    n = [float(v) for v in numbers]
    if len(n) == 4:
        x0, y0, x1, y1 = n
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    if len(n) < 6 or len(n) % 2:
        raise ValueError("an outline needs 4 numbers or 3 and more corners")
    return [[n[i], n[i + 1]] for i in range(0, len(n), 2)]


def finish_frame(work, png_dir, k, view, found, crop, size, radius, pull, near=None, states=None, covered=None,
                 sharp=None):
    """Second pass of the layer for frame k: soft edge and colour from the picture (view, the
    cropped frame) and the outline the first pass kept. covered: true where something stands in front
    of the speaker. near = ((k - 1, its view), (k + 1, its
    view)) steadies the outline with those two frames when both have one. sharp: see soft_edge (near).
    Writes the RGBA frame;
    returns the cut-out's box as fractions of the source picture, or None."""
    from PIL import Image
    (cx, cy, cw, ch), (W, H) = crop, size
    dst = os.path.join(png_dir, "%06d.png" % k)
    if not found:
        save_image(dst, np.zeros((ch, cw, 4), np.uint8), compress_level=1)
        return None

    def outline(i):
        return load_grey(os.path.join(work, "%06d.p.png" % i)).astype(np.float32) / 255.0
    probs = [outline(k)]
    if near is not None and near[0] is not None and near[1] is not None and states[near[0][0]] and states[near[1][0]]:
        probs += [outline(near[0][0]), outline(near[1][0])]
    some = np.maximum.reduce(probs) > 0
    rgba = np.zeros((ch, cw, 4), np.uint8)
    if not some.any():
        save_image(dst, rgba, compress_level=1)
        return None
    win = window(some, 6 * radius + 20, some.shape)                 # all the work is near the figure
    probs, view = [p[win] for p in probs], view[win]
    prob = probs[0]
    if len(probs) == 3:
        prob = steady_outline(prob, probs[1], probs[2], view, near[0][1][win], near[1][1][win])
    if covered is not None:
        covered = covered[win]
        prob = np.where(covered, 0, prob)
    prob = tidy(prob)
    alpha = soft_edge(prob, view, radius, sharp)
    if covered is not None:
        alpha[covered] = 0
    colour = pull_colour(view, alpha, radius) if pull else np.where(alpha[..., None] > 0, view, 0)
    rgba[win] = np.dstack([colour, (alpha * 255).round().astype(np.uint8)])
    save_image(dst, rgba, compress_level=1)
    ys, xs = np.nonzero(alpha > 0.5)
    if not len(xs):
        return None
    ys, xs = ys + win[0].start, xs + win[1].start
    return [round((cx + xs.min()) / W, 4), round((cy + ys.min()) / H, 4),
            round((cx + xs.max() + 1) / W, 4), round((cy + ys.max() + 1) / H, 4)]


def near_window(wb, shape):
    """Slices of the part of a picture to search for the person at box wb: wide enough for an arm
    that reaches out after the track's last sample. The detectors see the person larger there than
    in the whole picture, and work is saved. Its size hangs mostly on the height of the box, which
    changes little, so the person is seen at about the same scale in every frame."""
    h, w = shape
    bw, bh = wb[2] - wb[0], wb[3] - wb[1]
    half_w, half_h = max(0.75 * bw, 0.55 * bh, 32.0), max(0.65 * bh, 32.0)
    cx, cy = (wb[0] + wb[2]) / 2, (wb[1] + wb[3]) / 2
    ya, yb = int(min(max(0, cy - half_h), max(0, h - 64))), int(max(min(h, math.ceil(cy + half_h)), min(h, 64)))
    xa, xb = int(min(max(0, cx - half_w), max(0, w - 64))), int(max(min(w, math.ceil(cx + half_w)), min(w, 64)))
    return slice(ya, yb), slice(xa, xb)


def outline_frame(tools, work, k, view, wb, radius, crop, size):
    """First pass of the layer for frame k: the speaker's outline in the cropped picture `view`,
    the speaker being near the box wb (in view pixels). tools = (person detector, refiner or None).
    Writes the outline to the work folder and returns True, or returns False when the detector
    does not find the speaker."""
    mask_detector, refine = tools
    whole, win = view.shape[:2], near_window(wb, view.shape[:2])
    view = view[win]
    wb = [wb[0] - win[1].start, wb[1] - win[0].start, wb[2] - win[1].start, wb[3] - win[0].start]
    dets = mask_detector(view)
    best, score = None, 0.3
    for d in dets:
        if d["label"] == "person" and d.get("mask") is not None:
            o = iou(wb, d["box"])
            if o > score:
                best, score = d, o
    if best is None:
        return False
    prob = best["mask"].astype(np.float32) / 255.0 if best["mask"].dtype == np.uint8 else best["mask"]
    things = [d for d in dets if d["label"] != "person" and d.get("mask") is not None and d["score"] >= 0.5]
    body = widen(prob > 0.5, radius) if things else None
    for d in things:                                         # things in the speaker's hands
        m = det_mask(d, prob.shape, 0.5)
        if (m & body).any() and m.sum() < 0.1 * body.sum():
            prob = np.maximum(prob, m.astype(np.float32))
    if refine is not None:
        prob = refine(view, prob, best["box"])
    part = prob
    prob = np.zeros(whole, np.float32)
    prob[win] = part
    prob = to_border(prob, crop, size, round(radius) + 2)
    save_image(os.path.join(work, "%06d.p.png" % k), (np.clip(prob, 0, 1) * 255).round().astype(np.uint8),
               compress_level=1)
    return True


LEGS = [KEYPOINTS.index(side + part) for part in ("hip", "knee", "ankle") for side in ("left_", "right_")]


def runs(values):
    """[(first, last, value)] for stretches of equal values."""
    out = []
    for i, v in enumerate(values):
        if out and out[-1][2] == v:
            out[-1][1] = i
        else:
            out.append([i, i, v])
    return [tuple(r) for r in out]


def cut_sides(box, W, H):
    """The sides of the picture that cut a figure with this box (fractions), within 2 pixels."""
    if box is None:
        return ()
    return tuple(k for k, hit in (("left", box[0] * W <= 2), ("top", box[1] * H <= 2), ("right", box[2] * W >= W - 2),
                                  ("bottom", box[3] * H >= H - 2)) if hit)


def lost_parts(work, state, most):
    """Stretches (first, last) of fewer than `most` frames whose outline is suddenly smaller than those around
    it, as when a detector loses an arm; and the outlines' areas."""
    from concurrent.futures import ThreadPoolExecutor
    from scipy.ndimage import median_filter
    path = lambda k: os.path.join(work, "%06d.p.png" % k)
    with ThreadPoolExecutor(4) as pool:
        area = np.array(list(pool.map(lambda k: float((load_grey(path(k)) > 127).sum()) if state[k] else 0.0, range(len(state)))))
    whole = (area >= 0.96 * median_filter(area, 41, mode="nearest")) & (area > 0)
    return [(a, b) for a, b, ok in runs(whole.tolist())
            if not ok and a > 0 and b < len(state) - 1 and b - a + 1 < most and all(state[a - 1:b + 2])], area


def follow_outlines(refine, video, info, work, part, radius, crop, size, most=24):
    """First pass, with a refiner: where the detector lost a part for a moment, the outline of the frame before
    takes the place of its rough outline, frame by frame, so the refiner finds the arm again where it
    is now. An outline is replaced only by a bigger one. Returns the frames changed."""
    cx, cy, cw, ch = crop
    path = lambda k: os.path.join(work, "%06d.p.png" % k)
    changed = []
    pad = max(6, round(0.02 * size[0]))                             # a raised hand moves far from one frame to the next
    stretches, area = lost_parts(work, part["state"], most)
    for a, b in stretches:
        rough = load_grey(path(a - 1)) > 127
        for k, (t, rgb) in enumerate(frames(video, info, start=part["t_cam"][a], end=part["t_cam"][b] + 0.5 / info["fps"]), a):
            if k > b:
                break
            view = rgb[cy:cy + ch, cx:cx + cw]
            ys, xs = np.nonzero(rough)
            win = window(rough, pad + 50, rough.shape)
            y0, x0 = win[0].start, win[1].start
            box = [max(xs.min() - pad - x0, 0), max(ys.min() - pad - y0, 0),
                   min(xs.max() + pad + 1, cw) - x0, min(ys.max() + pad + 1, ch) - y0]
            prob = np.zeros(rough.shape, np.float32)
            prob[win] = refine(view[win].copy(), rough[win].astype(np.float32), box)
            prob = to_border(prob, crop, size, round(radius) + 2)
            if (prob > 0.5).sum() > area[k]:
                save_image(path(k), (np.clip(prob, 0, 1) * 255).round().astype(np.uint8), compress_level=1)
                changed.append(k)
            if (prob > 0.5).any():
                rough = prob > 0.5
    return changed


def mend_outlines(work, state, most=12):
    """Second pass, without a detector: what an outline lost for a moment is put back as far as the last whole
    outline before and the first whole one after have it in common. The colours are always the
    frame's own. Rewrites those outlines; returns the frames changed."""
    path = lambda k: os.path.join(work, "%06d.p.png" % k)
    changed = []
    stretches, area = lost_parts(work, state, most)
    for a, b in stretches:
        both = np.minimum(load_grey(path(a - 1)), load_grey(path(b + 1)))
        for k in range(a, b + 1):
            now = load_grey(path(k))
            if ((both > 127) & (now <= 127)).sum() > 0.01 * area[a - 1]:
                save_image(path(k), np.maximum(now, both), compress_level=1)
                changed.append(k)
    return changed


def look_of(view, w):
    """The colours in the window w of a picture, smoothed a little: to compare the same place at two times."""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(view[w].astype(np.float32), (1.5, 1.5, 0))


def stands_before(front, work, part, crop, size, video, info, samples):
    """For each thing of `front`, one True or False a frame: does the speaker stand on the camera's side of
    it? The outline alone does not tell: it can spill onto a lectern the speaker stands behind. So where
    the outline covers the thing, the picture is compared with the look of the thing when nobody is near
    it: the thing still looks like itself when the speaker is behind it. samples: (time, box) of the
    speaker in this file, to find moments when they are elsewhere; without such moments (fewer than 3)
    the thing is taken to be in front all the time."""
    from concurrent.futures import ThreadPoolExecutor
    (cx, cy, cw, ch), (W, H) = crop, size
    t_cam, state, n = np.array(part["t_cam"]), part["state"], len(part["state"])
    fps = info["fps"]
    half = max(2, int(round(fps / 4)))
    areas = []
    for f in front:
        m = front_mask([f], crop, size)
        ys, xs = np.nonzero(m)
        w = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)) if len(xs) else None
        areas.append((w, m[w] if w else None))

    def on_it(k, i):                                                # the outline's part on thing i
        w, m = areas[i]
        return (load_grey(os.path.join(work, "%06d.p.png" % k))[w] > 127) & m

    def shares(k):
        if not state[k]:
            return [0.0] * len(areas)
        p = load_grey(os.path.join(work, "%06d.p.png" % k))
        return [float((p[w][m] > 127).mean()) if w else 0.0 for w, m in areas]
    with ThreadPoolExecutor(4) as pool:
        share = np.array(list(pool.map(shares, range(n)))).reshape(n, len(areas))
    answer = [[False] * n for _ in front]
    for i, (name, c) in enumerate(front):
        touched = np.flatnonzero(share[:, i] > 0.005)
        if not len(touched):
            continue
        x0, x1 = min(x for x, _ in c) - 0.02, max(x for x, _ in c) + 0.02
        free = sorted((t for t, b in samples if b[2] < x0 or b[0] > x1), key=lambda t: abs(t - t_cam[n // 2]))
        pick = []
        for t in free:
            if len(pick) < 9 and all(abs(t - u) >= 0.3 for u in pick):
                pick.append(t)
        if len(pick) < 3:
            say(f"layer: the speaker is never away from the {name}, so it is taken to stand in front of them")
            continue
        w = areas[i][0]
        seen = []
        for t in pick:
            for _, rgb in frames(video, info, start=t, end=t + 1.6 / fps):
                seen.append(look_of(rgb[cy:cy + ch, cx:cx + cw], w))
                break
        usual = np.median(np.stack(seen), 0)
        votes = []                                                  # (frame, in front?) every few frames where they touch
        for a, b in [(g[0], g[-1]) for g in np.split(touched, np.flatnonzero(np.diff(touched) > 2 * half) + 1)]:
            for t, rgb in frames(video, info, every=3 / fps, start=t_cam[a], end=t_cam[b] + 0.5 / fps):
                k = int(np.argmin(np.abs(t_cam - t)))
                if share[k, i] <= 0.005:
                    continue
                o = on_it(k, i)
                other = np.abs(look_of(rgb[cy:cy + ch, cx:cx + cw], w) - usual).max(2) > OTHER
                # a sliver along its edge is the outline's inaccuracy, not a person in front
                votes.append((k, float(other[o].mean()) if share[k, i] > 0.03 else 0.0))
        if votes:
            ks, q = np.array([v[0] for v in votes]), np.array([v[1] for v in votes])
            for k in range(max(0, touched[0] - half), min(n, touched[-1] + half + 1)):
                near = np.abs(ks - k) <= half
                if near.any():
                    answer[i][k] = bool(np.median(q[near]) > 0.35)
    return answer


OTHER = 9.0                                                         # levels of 255 that make a place look different


def speaker_samples(track, video, part):
    """(time, box) of the person of this layer in the whole file (from the track), else in this part."""
    if track:
        with open(track) as f:
            tr = json.load(f)
        base = os.path.splitext(os.path.basename(video))[0]
        idx = [i for i, x in enumerate(tr["files"]) if os.path.basename(x["file"]).split(".")[0] == base.split(".")[0]]
        mine = {(round(t, 3), tuple(b)) for t, b in zip(part["ts"], part["boxes"])}
        for p in tr["people"]:
            s = [(t, b) for t, b, i in zip(p["t_cam"], p["box"], p["file"]) if i in idx]
            if any((round(t, 3), tuple(b)) in mine for t, b in s):
                return s
    return list(zip(part["ts"], part["boxes"]))


def hidden_legs(front, t_cam, state, ts, legs, before):
    """Which hips, knees and ankles lie behind a thing of `front`, as stretches of frames. ts, legs: the
    track's samples and their six points (as fractions, order LEGS); a frame takes the nearest sample.
    before: see stands_before; what the speaker stands in front of hides nothing."""
    out = []
    at = [i for i, v in enumerate(legs) if v]
    if not at:
        return out
    when = np.array([ts[i] for i in at])
    for (name, outline), b in zip(front, before):
        per = []
        for t, st in zip(t_cam, [st and not v for st, v in zip(state, b)]):
            k = at[int(np.argmin(np.abs(when - t)))] if st else None
            per.append(() if k is None else tuple(KEYPOINTS[LEGS[j]] for j, (x, y) in enumerate(legs[k])
                                                  if within(outline, x, min(y, 0.999))))
        out += [{"first": a, "last": b, "by": name, "points": list(v)} for a, b, v in runs(per) if v]
    return out


def edges_met(front, crop, size, matte, n, before, threads=8, least=0.02, gap=10):
    """Where the finished figure's edge runs along a thing of `front` (within 3 px, over at least `least` of
    the picture's height) without the speaker standing before it: there the thing cuts the figure, or
    just touches it. matte(k): the matte of frame k of n. Returns stretches of frames with the heights
    between which that happens; breaks of fewer than `gap` frames are bridged."""
    from concurrent.futures import ThreadPoolExecutor
    H = size[1]
    places = []
    for f in front:
        m = front_mask([f], crop, size)
        near = window(m, 6, m.shape) if m.any() else None
        places.append((m[near] if near else None, near))

    def one(k):
        solid, got = matte(k) > 127, []
        for i, (m, near) in enumerate(places):
            rows = np.zeros(0, int)
            if near and not before[i][k]:
                rows = np.flatnonzero((widen(solid[near], 3) & m).any(1))
            got.append((rows[0] + near[0].start + crop[1], rows[-1] + 1 + near[0].start + crop[1])
                       if len(rows) >= least * H else None)
        return got
    with ThreadPoolExecutor(max(1, threads)) as pool:
        per = list(pool.map(one, range(n)))
    out = []
    for i, (name, _) in enumerate(front):
        spans = [v[i] for v in per]
        found = []
        for k, v in enumerate(spans):
            if v is None:
                continue
            if found and k - found[-1]["last"] <= gap:
                r = found[-1]
                r["last"], r["y"] = k, [min(r["y"][0], v[0]), max(r["y"][1], v[1])]
            else:
                found.append({"first": k, "last": k, "by": name, "y": list(v)})
        out += [dict(r, y=[round(float(v) / H, 4) for v in r["y"]]) for r in found]
    return out


def join_layers(parts, out):
    """Put layers made one after the other with the same window together, without encoding again."""
    metas = []
    for path in parts:
        with open(path) as f:
            metas.append(json.load(f))
    base = [os.path.join(os.path.dirname(os.path.abspath(path)), "") for path in parts]
    a = metas[0]
    fps = float(Fraction(a["fps"]))
    at, first = [], 0
    for i, m in enumerate(metas):
        for k in ("size", "crop", "fps", "source_size", "time", "outline", "packed_layout", "front"):
            if m.get(k) != a.get(k):
                die(f"{parts[i]} does not fit {parts[0]}: {k} is {m.get(k)}, not {a.get(k)}")
        if (m.get("bright") or {}).get("gain") != (a.get("bright") or {}).get("gain"):
            die(f"{parts[i]} does not fit {parts[0]}: another gain")
        due = a["t0"] + a["rate"] * first / fps
        if abs(m["t0"] - due) > 0.5 / fps:
            die(f"{parts[i]} starts at {m['t0']:.3f} s; the part before it ends at {due:.3f} s")
        at.append(first)
        first += m["frames"]
    new = dict(a)
    for ext, get in ((".webm", lambda m: m["video"]), (".mp4", lambda m: m.get("packed")),
                     ("_bright.mp4", lambda m: (m.get("bright") or {}).get("file"))):
        names = [get(m) for m in metas]
        if not all(names):
            continue
        listing = out + ext + ".list"
        with open(listing, "w") as f:
            f.writelines("file '%s'\n" % (b + n).replace("'", "'\\''") for b, n in zip(base, names))
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy"]
                           + (["-metadata:s:v:0", "alpha_mode=1"] if ext == ".webm" else ["-movflags", "+faststart"])
                           + [out + ext], capture_output=True, text=True)
        os.remove(listing)
        if r.returncode:
            die("could not join: " + r.stderr.strip()[-400:])
    shift = lambda key: [dict(r, first=r["first"] + o, last=r["last"] + o) for m, o in zip(metas, at) for r in m.get(key, [])]
    name = os.path.basename(out)
    new.update({"video": name + ".webm" if all(m["video"] for m in metas) else None,
                "codec": a["codec"] if all(m["video"] for m in metas) else None, "packed": name + ".mp4" if a.get("packed") else None, "png": None, "frames": first,
                "box": [b for m in metas for b in m["box"]], "state": [v for m in metas for v in m["state"]],
                "cut_off": shift("cut_off"), "hidden": shift("hidden"), "before": shift("before"), "meets": shift("meets"),
                "cut_off_share": {k: round(sum(m["cut_off_share"][k] * m["frames"] for m in metas) / first, 3)
                                  for k in a["cut_off_share"]},
                "timestamps_off_grid": [i + o for m, o in zip(metas, at) for i in m["timestamps_off_grid"]][:50],
                "mended": [i + o for m, o in zip(metas, at) for i in m.get("mended", [])],
                "parts": [{"first": o, "frames": m["frames"], "source": m["source"], "t_cam0": m["t_cam0"]} for m, o in zip(metas, at)]})
    if a.get("bright"):
        new["bright"] = dict(a["bright"], file=name + "_bright.mp4")
    write_json(out + ".json", new)
    say(f"join: {len(metas)} parts, {first} frames ({first / fps:.1f} s) in {out}{'.webm' if new['video'] else '.mp4'}")
    return new


def run_layer(video, out, mask_detector, pose_detector=None, track=None, event=None, start=None, duration=None,
              margin=0.06, band=None, pull=True, png=False, packed=False, crf=24, budget=None, hold=6,
              track_fps=5.0, fps=None, refine=None, full_frame=False, outlines_only=False, threads=8, workers=1,
              steady=False, window_at=None, front=(), brighten=None, webm=True):
    """The layer command, in two passes. The first reads the video and finds the speaker's outline
    in every frame (the detectors: GPU), keeping the outlines in OUT_work/. The second reads the
    video again, makes the soft edge and the colour (CPU only) and encodes. With outlines_only it
    stops after the first pass; the same call without it then needs no detector. Returns True when
    done, False when the budget ran out."""
    began = time.time()
    if band is None:                    # a sharper outline needs a narrower band to look for the edge in
        band = 0.003 if refine is not None else 0.006
    refined = refine is not None
    info = probe(video)
    W, H = info["width"], info["height"]
    rate = info["rate"]
    every = None
    if fps and fps < info["fps"] * 0.99:
        step = max(1, int(round(info["fps"] / fps)))
        rate, every = info["rate"] / step, step / info["fps"]
    t_a = info["video_start"] + (start or 0.0)
    t_b = t_a + duration if duration else info["video_start"] + info["duration"] + 1.0
    crate, coffset, found = clock(event, video)
    part_path, png_dir, work = out + ".part.json", out + "_png", out + "_work"
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    part = None
    key = [os.path.abspath(video), t_a, t_b, str(rate), margin, band, pull, full_frame, refined]
    if window_at:
        window_at = [int(v) for v in window_at]
        x, y, w, h = window_at
        if min(x, y) < 0 or min(w, h) < 16 or x + w > W or y + h > H or any(v % 2 for v in window_at):
            die(f"--crop must be even numbers inside the {W} x {H} picture")
        key.append(window_at)
    if os.path.exists(part_path):
        with open(part_path) as f:
            part = json.load(f)
        if part.get("key") != key:
            part = None
    if part is None:
        # where the speaker is during this part, in the file's own time
        if track:
            with open(track) as f:
                tr = json.load(f)
            names = [os.path.splitext(os.path.basename(f["file"]))[0] for f in tr["files"]]
            base = os.path.basename(video)
            idx = [i for i, n in enumerate(names)
                   if n in (base, os.path.splitext(base)[0]) or os.path.splitext(n)[0] == os.path.splitext(base)[0]]
            if not idx:
                die(f"{track} does not cover {base}")

            def part_of(p):                                 # this person's samples in this part of this file
                return [k for k in range(len(p["t"])) if p["file"][k] in idx and t_a - 2 <= p["t_cam"][k] <= t_b + 2]

            def at_front(p):                                # the speaker score over this part only
                return 0.0 if p.get("still") else sum(p["box"][k][3] - p["box"][k][1] for k in part_of(p)
                                                      if p["box"][k][1] < HEAD_LOW)
            sp = max(tr["people"], key=at_front, default=None)
            if sp is None or at_front(sp) <= 0:
                die(f"{track} has nobody at the front in this part of the recording")
            pick = part_of(sp)
            say(f"layer: the person at the front in this part is {sp['id']}")
            ts, boxes = [sp["t_cam"][k] for k in pick], [sp["box"][k] for k in pick]
            points = [sp["keypoints"][k] for k in pick]
        else:
            if pose_detector is None:
                die("layer needs --track or a detector for body points")
            tr = run_track([video], None, pose_detector, fps=track_fps, start=start, duration=duration, cache=False,
                           workers=workers)
            sp = next((p for p in tr["people"] if p["speaker"]), None)
            ts, boxes, points = (sp["t_cam"], sp["box"], sp["keypoints"]) if sp else ([], [], [])
        inside_t = [b for t, b in zip(ts, boxes) if t_a - 1 <= t <= t_b + 1]
        if not inside_t:
            die("the speaker is not in view in this part of the recording")
        b = np.array(inside_t)
        if window_at:
            crop = window_at
        elif full_frame:
            crop = [0, 0, W, H]
        else:
            mx, my = margin * W, margin * W
            x0 = int(max(0, math.floor((b[:, 0].min() * W - mx) / 2) * 2))
            y0 = int(max(0, math.floor((b[:, 1].min() * H - my) / 2) * 2))
            x1 = int(min(W, math.ceil((b[:, 2].max() * W + mx) / 2) * 2))
            y1 = int(min(H, math.ceil((b[:, 3].max() * H + my) / 2) * 2))
            crop = [x0, y0, x1 - x0, y1 - y0]
        part = {"key": key, "crop": crop, "ts": ts, "boxes": boxes,
                "legs": [[[round(v, 4) for v in p[i][:2]] for i in LEGS] if p else None for p in points], "t_cam": [], "box": [], "state": [], "outlined": False}
        write_json(part_path, part)
    cx, cy, cw, ch = part["crop"]
    ts, boxes = part["ts"], part["boxes"]
    radius = max(1.0, band * W)
    complete, n_new = True, 0
    if not part["outlined"]:
        states = part["state"]
        ones = [k for k, x in enumerate(states) if x == 1]
        last = ones[-1] if ones else None                   # the outline a missed frame may borrow, and how
        held = states[last:].count(2) if ones else 0        # often it was borrowed already
        resume = part["t_cam"][-1] if states else None      # read that frame again: keeps the same frames
        base, handed, cut = len(states), [0], [False]

        def jobs():
            for t, rgb in frames(video, info, every=every, start=t_a if resume is None else resume, end=t_b):
                if resume is not None and t <= resume + 1e-6:
                    continue
                if budget and handed[0] and time.time() - began > budget:
                    cut[0] = True
                    return
                want = box_at(ts, boxes, t)
                k = base + handed[0]
                handed[0] += 1
                if want is None:
                    yield round(t, 6), (k, None, None)
                else:
                    yield round(t, 6), (k, rgb[cy:cy + ch, cx:cx + cw].copy(),
                                        [want[0] * W - cx, want[1] * H - cy, want[2] * W - cx, want[3] * H - cy])

        def make_tools():
            return maker(mask_detector, workers)(), (maker(refine, workers)() if refine is not None else None)

        def outline_job(tools, job):
            k, view, wb = job                               # None: the track has no speaker at this time
            return None if view is None else outline_frame(tools, work, k, view, wb, radius, part["crop"], (W, H))
        for t, found_it in farm(make_tools, outline_job, jobs(), workers):
            k = len(part["t_cam"])
            if found_it:
                last, held, state = k, 0, 1
            elif found_it is False and last is not None and held < hold:    # missed: borrow the last outline
                shutil.copyfile(os.path.join(work, "%06d.p.png" % last), os.path.join(work, "%06d.p.png" % k))
                held, state = held + 1, 2
            else:
                state = 0
            part["t_cam"].append(t)
            part["state"].append(state)
            n_new += 1
            if n_new % 100 == 0:
                write_json(part_path, part)
                say(f"layer: outline for {len(part['t_cam'])} frames, {(time.time() - began) / n_new:.3f} s a frame")
        complete = not cut[0]
    if complete and not part["outlined"]:
        if refine is not None:
            part["followed"] = follow_outlines(refine, video, info, work, part, radius, part["crop"], (W, H))
        part["outlined"] = True
        del part["box"][:]
        say(f"layer: outlines for {len(part['t_cam'])} frames done, {time.time() - began:.0f} s")
    write_json(part_path, part)
    if not complete:
        say(f"layer: budget used after the outlines of {len(part['t_cam'])} frames; run again to continue")
        return False
    n = len(part["t_cam"])
    if not n:
        die("no frames in this part of the recording")
    if outlines_only:
        return True
    way = [bool(steady), [list(f) for f in front]]
    if part.get("way", [part.get("steady", False), []]) != way:     # the second pass was begun another way
        del part["box"][:]
    part["way"] = way
    if "mended" not in part:
        part["mended"] = sorted(set(part.get("followed", []) + mend_outlines(work, part["state"])))
        write_json(part_path, part)
    before = part.get("before")                                     # of each thing: stands the speaker in front of it?
    if before is None or len(part["box"]) == 0:
        before = part["before"] = stands_before(front, work, part, part["crop"], (W, H), video, info,
                                                speaker_samples(track, video, part)) if front else []
    covers = {}

    def covered(k):                                                 # what the things in front hide in frame k
        these = tuple(i for i, b in enumerate(before) if not b[k])
        if these not in covers:
            covers[these] = front_mask([front[i] for i in these], part["crop"], (W, H)) if these else None
        return covers[these]
    first = len(part["box"])
    if first < n:                                                   # second pass: no detector
        from concurrent.futures import ThreadPoolExecutor
        threads = max(1, threads)
        after = part["t_cam"][first - 1] if first else None
        with ThreadPoolExecutor(threads) as pool:
            chunk, ahead = [], [None]                               # ahead: the frame before the chunk

            def flush(end):
                count = len(chunk) - (1 if steady and not end else 0)   # steady: the last waits for the next frame
                if count < 1:
                    return

                def one(i):
                    k, view = chunk[i]
                    near = (chunk[i - 1] if i else ahead[0], chunk[i + 1] if i + 1 < len(chunk) else None) if steady else None
                    return finish_frame(work, png_dir, k, view, part["state"][k] > 0, part["crop"], (W, H), radius, pull,
                                        near, part["state"], covered(k), 0.001 * W if refined else None)
                part["box"] += list(pool.map(one, range(count)))
                ahead[0] = chunk[count - 1]
                del chunk[:count]
                write_json(part_path, part)
                if len(part["box"]) % 480 < 4 * threads:
                    say(f"layer: {len(part['box'])} of {n} frames cut out")
            for t, rgb in frames(video, info, every=every, start=t_a if after is None else after, end=t_b):
                if after is not None and t <= after + 1e-6:
                    if steady and abs(t - after) <= 1e-6:
                        ahead[0] = (first - 1, rgb[cy:cy + ch, cx:cx + cw].copy())
                    continue
                k = len(part["box"]) + len(chunk)
                if k >= n:
                    break
                if abs(t - part["t_cam"][k]) > 1e-4:
                    die("the video did not give the same frames in the second pass")
                chunk.append((k, rgb[cy:cy + ch, cx:cx + cw].copy()))
                if len(chunk) >= 4 * threads:
                    flush(False)
                    if budget and time.time() - began > budget and len(part["box"]) < n:
                        complete = False
                        break
            if complete:
                flush(True)
        if complete and len(part["box"]) < n:
            die("the video ended early in the second pass")
    if not complete:
        say(f"layer: budget used after {len(part['box'])} of {n} frames were cut out; run again to continue")
        return False
    say(f"layer: {n} frames cut out in {time.time() - began:.0f} s; encoding")
    encode_layer(png_dir, rate, n, out + ".webm" if webm else None, crf, out + ".mp4" if packed else None,
                 bright=out + "_bright.mp4" if brighten else None, gain=brighten or 1.0)

    def matte(k):
        from PIL import Image
        return patient(lambda: np.asarray(Image.open(os.path.join(png_dir, "%06d.png" % k)))[..., 3])
    meets = edges_met(front, part["crop"], (W, H), matte, n, before, threads) if front else []
    sides = [cut_sides(b, W, H) for b in part["box"]]
    t0 = part["t_cam"][0]
    late = [i for i, t in enumerate(part["t_cam"]) if abs(t - (t0 + i / float(rate))) > 0.5 / float(rate)]
    meta = {"version": 1, "tool": "evpeople layer", "video": os.path.basename(out) + ".webm" if webm else None,
            "codec": "VP9 with alpha (yuva420p) in WebM" if webm else None,
            "packed": os.path.basename(out) + ".mp4" if packed else None,
            "packed_layout": "H.264; left half colour, right half matte (white = solid)" if packed else None,
            "png": os.path.basename(png_dir) + "/%06d.png" if png else None,
            "size": [cw, ch], "source": os.path.abspath(video), "source_size": [W, H], "crop": [cx, cy, cw, ch],
            "fps": f"{rate.numerator}/{rate.denominator}", "frames": n, "t_cam0": t0,
            "t0": round(crate * t0 + coffset, 6), "rate": crate, "time": "event" if found else "file",
            "timing": "frame n is at t = t0 + rate * n / fps",
            "coordinates": "box: x and y as fractions of the source picture, origin top left",
            "box": part["box"], "state": part["state"],
            "states": "1 outline found, 2 outline held from the frame before, 0 speaker not in view",
            "mended": part["mended"],
            "cut_off": [{"first": a, "last": b, "sides": list(v)} for a, b, v in runs(sides) if v],
            "cut_off_share": {k: round(sum(k in v for v in sides) / n, 3) for k in ("left", "top", "right", "bottom")},
            "front": [{"name": name, "corners": c} for name, c in front],
            "hidden": hidden_legs(front, part["t_cam"], part["state"], part["ts"], part.get("legs") or [], before),
            "before": [{"first": a, "last": b, "of": name} for (name, _), v in zip(front, before) for a, b, on in runs(v) if on],
            "meets": meets,
            "bright": {"file": os.path.basename(out) + "_bright.mp4", "gain": brighten, "how": BRIGHT} if brighten else None,
            "outline": "person detector" + (", sharpened by " + getattr(refine, "name", "a refiner") if refined else "")
                       + (", steadied over three frames where the picture is still" if steady else ""),
            "edge": "soft: graded band of about %d px that follows the picture's edges" % round(radius),
            "colour": "as recorded; in the soft edge pulled from just inside the figure" if pull else "as recorded",
            "timestamps_off_grid": late[:50]}
    write_json(out + ".json", meta)
    if not png:
        shutil.rmtree(png_dir, ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)
    os.remove(part_path)
    say(f"layer: wrote {out + ('.webm' if webm else '.mp4')} ({cw}x{ch}, {n} frames) in {time.time() - began:.0f} s in all")
    return True


# ---------------------------------------------------------------- command line

class Later:
    """A detector that is only loaded when first used."""

    def __init__(self, make, name=None):
        self.make, self.it, self.name = make, None, name

    def __call__(self, *a):
        if self.it is None:
            self.it = self.make()
        return self.it(*a)


def main():
    ap = argparse.ArgumentParser(description="People in event recordings: masks, tracks, cut-out speaker layer.",
                                 epilog="See the text at the top of this file for the output formats.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--workers", type=int, default=1,
                       help="processes that share the GPU for detecting (default 1; 3 or 4 help on a busy machine)")
        p.add_argument("--event", help="evsync.py timeline, for event time")
        p.add_argument("--budget", type=float, help="stop after this many seconds (exit status 3); run again to continue")
        p.add_argument("--device", help="cuda or cpu (default: cuda when there is one)")
        p.add_argument("--half", action="store_true", help="half precision on the GPU (faster, outlines differ a little)")
        p.add_argument("--weights", help="folder for the detector weights (default: K3D_WEIGHTS, else PyTorch's)")
        p.add_argument("--start", type=float, help="seconds from the first frame of the video")
        p.add_argument("--duration", type=float, help="seconds")

    p = sub.add_parser("mask", help="person masks for a video or a folder of frames")
    p.add_argument("input", nargs="+", help="a folder of frames, or the video files of one recording in order")
    p.add_argument("-o", "--out", required=True, help="folder for the masks")
    p.add_argument("--fps", type=float, default=2.0, help="masks per second of video (default 2)")
    p.add_argument("--widen", type=float, default=0.012, help="grow masks by this fraction of the width (default 0.012)")
    p.add_argument("--score", type=float, default=0.25, help="lowest detector score that counts (default 0.25)")
    p.add_argument("--carry", default=",".join(CARRY), help="labels masked when they touch a person")
    p.add_argument("--frames-only", action="store_true",
                   help="only save the frames (with --save-frames); run again without it for the masks")
    p.add_argument("--spare-still", action="store_true",
                   help="the input is a folder of masks from a video: write them again without what never moves")
    p.add_argument("--still-minutes", type=float, default=10.0, help="how long a thing must stay put (default 10)")
    p.add_argument("--colmap", action="store_true", help="black where people are, named <frame file name>.png")
    p.add_argument("--save-frames", action="store_true", help="video input: also write each frame as a JPEG")
    p.add_argument("--video", help="video input: also write the masks as a lossless grey video (.mkv)")
    p.add_argument("--width", type=int, help="video input: scale frames down to this width first")
    common(p)

    p = sub.add_parser("track", help="each person over time, and who the speaker is")
    p.add_argument("videos", nargs="+", help="the files of one recording, in order; or a mask folder with saved frames")
    p.add_argument("-o", "--out", required=True, help="track JSON")
    p.add_argument("--fps", type=float, default=5.0, help="samples per second (default 5)")
    p.add_argument("--width", type=int, default=960, help="analyse at this width (default 960)")
    p.add_argument("--gap", type=float, default=2.0, help="seconds a person may go unseen within one piece (default 2)")
    p.add_argument("--stitch", type=float, default=20.0, help="longest gap, in seconds, joined into one identity (default 20)")
    p.add_argument("--min-seconds", type=float, default=1.0, help="drop people seen for less (default 1)")
    p.add_argument("--redo", action="store_true", help="detect again even if detections are kept")
    p.add_argument("--part", type=float, action="append", default=[], metavar="T",
                   help="follow nobody across this time (same clock as \"t\"): for two people taken for one, seen "
                        "by looking; can be given several times")
    p.add_argument("--still-minutes", type=float, default=10.0,
                   help="a 'person' in one place for this long without moving is a thing (default 10)")
    common(p)

    p = sub.add_parser("layer", help="the speaker cut out, as a video with transparency")
    p.add_argument("video")
    p.add_argument("-o", "--out", required=True, help="output path without extension")
    p.add_argument("--track", help="track JSON of this recording (default: track this part first)")
    p.add_argument("--fps", type=float, help="frames per second (default: the video's own)")
    p.add_argument("--margin", type=float, default=0.06, help="room around the speaker, fraction of the width (default 0.06)")
    p.add_argument("--band", type=float, help="soft edge width, fraction of the width (default 0.006; 0.003 with --refine)")
    p.add_argument("--refine", choices=["sam2"], help="sharpen the outline with SAM 2 (needs the sam2 package; slower)")
    p.add_argument("--steady", action="store_true",
                   help="steady the outline over three frames where the picture is still (second pass)")
    p.add_argument("--no-pull", action="store_true", help="keep the recorded colour in the soft edge")
    p.add_argument("--full-frame", action="store_true", help="do not crop to the speaker")
    p.add_argument("--png", action="store_true", help="keep the frames as RGBA PNGs too")
    p.add_argument("--outlines-only", action="store_true",
                   help="stop after the pass that needs the detectors; run again without it to finish (no GPU)")
    p.add_argument("--packed", action="store_true", help="also write the colour + matte MP4")
    p.add_argument("--no-webm", action="store_true", help="only the --packed MP4: the WebM takes most of the encoding time")
    p.add_argument("--crf", type=int, default=24, help="WebM quality, lower is better (default 24)")
    p.add_argument("--crop", help="X,Y,W,H: this window of the picture, in pixels (for a long layer made in pieces)")
    p.add_argument("--front", action="append", default=[], metavar="NAME=X0,Y0,X1,Y1",
                   help="a fixed thing that stands in front of the speaker, as fractions of the picture")
    p.add_argument("--brighten", type=float, metavar="G", help="also write OUT_bright.mp4, dark tones G times as bright")
    common(p)

    p = sub.add_parser("join", help="layers made one after the other with the same --crop, as one")
    p.add_argument("parts", nargs="+", help="the JSON files of the layers, in order")
    p.add_argument("-o", "--out", required=True, help="output path without extension")

    a = ap.parse_args()
    if a.cmd == "join":
        join_layers(a.parts, a.out)
        sys.exit(0)
    kw = {"device": a.device, "weights": a.weights, "half": a.half}
    if a.cmd == "mask":
        carry = tuple(c.strip() for c in a.carry.split(",") if c.strip())
        if len(a.input) > 1 and any(os.path.isdir(x) for x in a.input):
            die("mask takes one folder of frames, or video files")
        if a.spare_still:
            spare_still(a.input[0], a.out, 60.0 * a.still_minutes)
            sys.exit(0)
        ok = run_mask(a.input[0] if os.path.isdir(a.input[0]) else a.input, a.out,
                      None if a.frames_only else Later(lambda: TorchDetector("mask", keep=carry, **kw)), a.fps, a.start, a.duration,
                      a.widen, a.score, carry, a.colmap, a.save_frames, a.event, a.budget, a.video, a.width,
                      frames_only=a.frames_only, workers=a.workers)
    elif a.cmd == "track":
        ok = run_track(a.videos, a.out, Later(lambda: TorchDetector("pose", **kw)), a.event, a.fps, a.width, a.budget,
                       a.redo, a.gap, a.stitch, a.min_seconds, start=a.start, duration=a.duration,
                       still_seconds=60.0 * a.still_minutes, workers=a.workers, part=a.part) is not None
    else:
        try:
            window_at = [int(v) for v in a.crop.split(",")] if a.crop else None
            front = [(f.split("=")[0], corners(f.split("=")[1].split(","))) for f in a.front]
            if window_at and len(window_at) != 4:
                raise ValueError
        except (ValueError, IndexError):
            die("--crop wants X,Y,W,H and --front wants NAME=X0,Y0,X1,Y1 or NAME=X,Y,X,Y,X,Y ...")
        size = {"min_size": 480, "max_size": 800} if a.refine else {}     # it only says who and roughly where then
        if a.no_webm and not a.packed:
            die("--no-webm needs --packed, or there is nothing to write")
        ok = run_layer(a.video, a.out, Later(lambda: TorchDetector("mask", **size, **kw)),
                       None if a.track else Later(lambda: TorchDetector("pose", **kw)),
                       a.track, a.event, a.start, a.duration, a.margin, a.band, not a.no_pull, a.png, a.packed,
                       a.crf, a.budget, fps=a.fps, full_frame=a.full_frame,
                       refine=Later(lambda: Sam2Refiner(**kw), Sam2Refiner.name) if a.refine == "sam2" else None,
                       outlines_only=a.outlines_only, workers=a.workers, steady=a.steady, window_at=window_at,
                       front=front, brighten=a.brighten, webm=not a.no_webm)
    sys.exit(0 if ok else MORE)


if __name__ == "__main__":
    main()
