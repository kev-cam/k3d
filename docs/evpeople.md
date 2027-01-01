# evpeople.py: people, as masks, tracks and the speaker cut out

People were filmed from two or three viewpoints, which is not enough to rebuild them in 3D
honestly. So they are handled apart from the room:

    python evpeople.py mask  VIDEO [VIDEO ...] -o MASKS --save-frames   # people hidden, 2 masks a second
    python evpeople.py mask  FRAMES_DIR -o MASKS [--colmap]             # the same for a folder of frames
    python evpeople.py mask  MASKS --spare-still -o MASKS2              # without things that never move
    python evpeople.py track MASKS -o track.json --event event.json     # who is where, who is the speaker
    python evpeople.py layer VIDEO -o speaker --track track.json --refine sam2 --steady --packed
    python evpeople.py join  part1.json part2.json -o speaker           # pieces of a long layer as one

`mask` hides every person and what they carry, widened, for the camera solve and the splat
training. It errs on the side of too much. `track` follows each person through one recording
(box, 17 body points, a stable id) in event time and names the speaker: the person at the
front who stays. Where two people dressed alike cross, set the break by hand with `--part T`.
`layer` cuts the person at the front out with a soft edge: an H.264 file with the colour on the
left and the matte on the right (`--packed`), and VP9 with alpha in WebM (plays with transparency
in Chromium; checked in desktop Chromium only). Its JSON gives the time and the cut-out's box
for every frame, so the layer can be stood at the speaker's place in the rebuilt room.

`--front lectern=X0,Y0,X1,Y1` names a fixed thing that can stand in front of the speaker. It is
never part of the figure while it hides them; the JSON says which of the hips, knees and ankles
it hides, where its edge cuts the figure, and when the speaker stands in front of it instead. `cut_off` says where the picture's
own border cuts the figure, `mended` where an arm the detector lost was followed from the frame before. The colours are as recorded; `--brighten G` writes a second, lighter
copy and puts the gain and the formula in the JSON. Nothing is invented: what no camera saw is
not there.

It needs a Python with PyTorch and torchvision (Mask R-CNN and Keypoint R-CNN, BSD-3), and
ffmpeg. `layer --refine sam2` sharpens the outline with SAM 2 (Apache-2.0, optional).
Long jobs stop cleanly with `--budget SECONDS` and carry on when run again. On a shared GPU,
`mask --frames-only` and `layer --outlines-only` keep the GPU part short, and `--workers N` lets
N processes share it.

    python3 tests/test_evpeople.py      # synthetic scenes, stand-in detector; a few minutes

What it does not do: the audience seen from behind is masked but not tracked as individuals in
any useful way; a picture of a person is masked like a person; the speaker's back and whatever a
lectern or the picture's edge hides are missing.
