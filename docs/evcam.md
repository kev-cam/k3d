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
- Support is counted by standing place, not by frame: fifty frames from one spot must not outvote the rest. Frames of one
  hand-held take may not jump.
- `check --every 5` leaves single views out and finds them again; `check --hold NAME` leaves out a whole camera, which is the
  harder and more honest test.
- `speaker A.json B.json`: the speaker's place from two cameras at the same time.
- `export --scale`: COLMAP model with images and masks, `cameras.json` with directions and focal lengths over time, a top view.

On the synthetic test room, positions come out within 1 to 2 cm and focal lengths within 1%. On real footage expect a few tenths
of a metre for a tripod camera, and more for one that looks straight at a flat display. Look at overlays before believing a
low pixel error: during development a solve with 0.9 px error was wrong by two metres.
