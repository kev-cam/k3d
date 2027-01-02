# Picking this up

Results that name events, rooms or files stay in the git-ignored `work/` folder
(`sessions.json`, `rooms.md`, contact sheets). This file holds only what is general.

## Next steps

1. A better room from the pilot event. Its walls are splats scattered in depth, which close up only from where they
   were filmed: train walls and table tops as flat surfaces. (Clean plates of the tripod views, one picture without people
   each, are in. They help the tripod views and not the seats.)
2. Look at the VR seat in a real headset, and listen to the mixed sound. Neither has been done.
3. Take a second event in a different room through every stage, to find what was tuned to the first.
4. Cut the speaker out for a whole talk (about 10 hours of GPU for 70 minutes).
5. Put views from the rebuild into the finished video (`evdirect.py plan --virtual`).
6. Correct the spelling of technical terms in the captions from the text on the slides.
7. Measure one length in the room on site: the scale is estimated from the display's size.

## First check of the sync against hand alignment

One talk, a sound recorder as reference, eight files from one camcorder recording and three
separate recordings from a second camera:

- Counted from the first video frame, the hand alignment and `evsync.py` agree within one frame
  for 10 of the 11 files. The hand alignment is trusted to a frame; it cannot show drift.
- Both cameras ran 12 to 14 ppm off the recorder: about two frames over 80 minutes.
- In camcorder files the audio starts 24 to 108 ms before the first video frame, a different
  amount in each file. Anything that counts "from the start of the file" has to say which start.
- Fitted one file at a time, drift came out anywhere from -26 to +29 ppm; fitted as one
  recording it is one steady figure.

## What the VR seat asks for (assessment, not yet tested)

- The room itself is seen by every camera and still of every event held in it, so it can be
  rebuilt well and carries most of the sense of being there. This is the case for starting
  with the room that has the most events.
- People are seen from one to three viewpoints only. They will be faithful from seats near
  where a camera stood; their unseen side would have to be invented. Offer seats accordingly,
  and mark the rest.
- Sound has to be placed in the room (speaker, audience, room tone), not only cleaned.
- Slides can go in as flat images from the original decks, which is exact.

## Learned from the real sessions

- A camera writes one long recording as a chain of files (about 2 GB or 4 GB each),
  so a "camera" is a chain, not a file. The audio recorder usually spans the whole
  event and is the natural sync reference.
- Camera file names restart (`00000.MTS`, ...), so the same name turns up in many events.
  Matching moved files by name gave wrong answers; size plus Kdenlive's stored hash does not.
- One folder can show up in projects under several paths (other machines, other mounts,
  Windows drive letters). Those paths are identities only; nothing should be read through them.
- On a file system that ignores case, a transcode called `x.mts` passes for the original
  `x.MTS`. Only the size and hash tell them apart.
- Some projects were cut from joined or transcoded copies whose names were later reused.
  The originals are then "changed", not missing: look for the chain of camera files instead.
- A clip placed twice in a row on the timeline shows up as two alignments at about 50% each.
  The project cannot say which is right; the audio sync has to.
- SLR video and stills were often kept in a different tree from the event's video folder.
- Files copied from another system can arrive with permissions that stop them being read.
  The reader reports these as "unreadable" instead of guessing.

## Learned from the first event taken all the way

- A low pixel error does not prove a camera solve. One with 0.9 px was wrong by two metres; overlays and
  holding out a whole camera showed it.
- The wall display is the best target in a plain room: two cameras that see it at the same event time see the same
  slide, so its page gives matching points and a known shape.
- Ordinary feature matching found next to nothing between a tripod view and a hand-held one; a learned matcher did.
- Two cameras equally far from the speaker still had pictures 12 to 15 ms apart after sync by sound: cameras record
  picture and sound out of step by themselves.
- A room filmed on many evenings is not one still scene: the furniture moves. Points on moved things agree within an evening
  and disagree between evenings, and they pull cameras out of place until they are split by evening.
- Dropping the worst measurement and fitting again loses exactly the points that most views see. Fit robustly, then drop all
  misfits at once.
- A camera exposed for the display leaves the speaker nearly black. Lifting everything but the display works, at the
  price of some noise.
- A question in the middle of a talk is not question time; a change of rate finds it, the first cluster does not.
- ffmpeg reports success when a disk stops answering in the middle of a file, and after some seeks into camera
  files stamps frames 83 ms late (`-fflags +igndts` cures it). Check what came out.

## Decisions so far

- Results live with the event, in its `k3d` folder; shared things, such as room models, in `k3d/rooms/` at the top of the
  video tree. Large scratch files stay on another disk.
- Photographs: the raw file is the master, the JPEG a preview. Raw holds 14 bits per pixel against the JPEG's 8, which matters
  in a dark room with a bright display. `evstills.py develop` turns an event's raw files into 16-bit pictures with one white
  balance; `evcam.py photos` makes them views of the solve, and the room trainer uses all 16 bits. Raw also holds the noise that the camera smooths out of its JPEG, and
  it is not removed here: many views averaged by the training are to do that without losing what is real.
- Fit all frames together, on a grid finer than the video, simulating each camera's
  pixel size, blur and compression. Aim for alignment to about 0.1 pixel.
- Give more weight to keyframes and freshly coded blocks: codecs copy blocks between
  frames, so neighbouring frames are not independent samples.
- Work from original camera files, not edited exports.
- Insert original slide decks as flat images where available.
- Blender 5.3 or later: imports Gaussian splats natively, cannot export them. It mixes half-clear splats
  differently from the trainers, so a room looks wrong without a correction (see `blender/README.md`).

## Tests before paying for large jobs

- Leave one SLR still out of the fit, render from its position, compare.
- Halve the video size, reconstruct, compare with the full-size original.

## GP100

Pascal card. PyTorch dropped Pascal from its CUDA 12.8+ builds, and 2.14 is the last
release with CUDA 12.6 wheels, so pin that build (it works on this card):

    python3 -m venv .venv
    .venv/bin/pip install "torch<2.15" torchvision --index-url https://download.pytorch.org/whl/cu126
    .venv/bin/python -c "import torch; print(torch.cuda.get_device_name(), torch.ones(3).cuda().sum())"

The sync and session tools do not use the GPU.
