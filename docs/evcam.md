# evcam.py: where the cameras stood

`evcam.py` finds where the cameras of an event stood, from the recordings alone.

- `photos DIR PHOTOS.json`: adds photographs (from `evstills.py develop`) as views, each from its own place, with the focal
  length the camera wrote down as the starting value. They need no recordings. `--widest 1.7` leaves the narrow ones out.
- `match --learned`: matches pictures with a learned matcher (optional; needs `kornia` and PyTorch, a GPU helps). Finds far more
  between a tripod view and a hand-held one than the classic matcher.
- `display --pages DECK --outline SLIDES.json`: the wall display as a target. The deck's page found in a picture gives
  points on the display, the same points in every view whatever slide is showing. Without a deck, the corners in the slide file do.
- `solve`: starts from the display, then places every other view against the room points, its focal length included.
  `--from MODEL.json` starts from an earlier solve; with `--keep` that solve stays as it is and only new views are added.
- One room over many evenings: recordings and photographs of several events go into one solve, each marked with its event.
  - Chains of matches that put two places of one picture together are split where the evidence is weakest, instead of being
    thrown away. With many pictures of one room nearly every chain holds a false link somewhere.
  - Things that were moved between events (a lectern, plants, a table) get a point of their own for each evening. What is fixed to
    the building ties the evenings together. Nothing has to be marked by hand.
  - When COLMAP's first model has at least half of the tripods in one place each, which it was not told about, the solve starts
    from that whole model. `--reuse-start` solves again without running COLMAP again.
  - Views that the rough model could not hold are offered to the finished one again, and everything is refined once more.
- Support is counted by standing place, not by frame: fifty frames from one spot must not outvote the rest. Frames of one
  hand-held take may not jump.
- `check --every 5` leaves single views out and finds them again; `check --hold NAME` leaves out a whole camera, which is the
  harder and more honest test.
- `speaker A.json B.json`: the speaker's place from two cameras at the same time.
- The scale comes from something of standard size. A grid of ceiling tiles works well: flatten the ceiling at the height where pictures
  from different places agree, then count tiles. Check it against a second thing, and against the height of a hand-held camera.
- `export --scale`: COLMAP model with images and masks, `cameras.json` with directions and focal lengths over time, a top view.

On the synthetic test room, positions come out within 1 to 2 cm and focal lengths within 1%. On real footage expect a few tenths
of a metre for a tripod camera, and more for one that looks straight at a flat display. Look at overlays before believing a
low pixel error: during development a solve with 0.9 px error was wrong by two metres.
