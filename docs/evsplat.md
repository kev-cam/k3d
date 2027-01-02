# evsplat.py: the room as Gaussian splats

From solved cameras, pictures and masks it trains the static room as Gaussian
splats. People and the display are masked out and never train it. Every picture gets its own colour correction, so cameras
with different exposure, and evenings months apart, still describe one room. Each splat carries a count of the distinct
camera places that saw it, and a trust from 0 to 1, so a viewer can fade what is a guess.

- A 16-bit TIFF beside a picture (`b.tif` for `b.jpg` or `b.view.jpg`) is used in its place, so the solve can work on a
  brightened view and the room is trained on everything the raw file holds.
- `evsplat.py depths` (optional) estimates distances from each single picture with a small learned model that runs on this
  machine, and fits them to the solved points. `train --depths` starts from them. It helps where the room was filmed from
  one corner only: there the pictures alone cannot tell how far away things are. Such places keep their low count.
- `evsplat.py train` or `holdout` (some pictures left out and compared). `--near 0.2 --clear-cameras 0.35` in a solve in
  metres keep the space just in front of each lens empty. `--refine-poses` lets the training correct the cameras a little.
  `--turn-minutes 9` stops after nine minutes with a checkpoint, for a GPU that others use too; run it again to go on.
- `--weight REGEX=W` shows some pictures more or less often in training (0 = never). `--spread-weight` presses what one pixel shows
  together at one distance: plain walls become thinner sheets. New and little tried; off unless asked for.
- `evsplat.py tidy` makes the room fit for showing: a clean, flat, dark surface at the display's four corners instead of
  smears (the slide is drawn on it; the JSON says that it was put there and not filmed), no haze at the lenses, and nothing
  that the pictures hardly back. `--box` cuts what lies outside the room, for example reflections behind a window.
  `--free-view REGEX` names the pictures that saw the display free, and takes out what was put in the way by mistake.
- `evsplat.py render` draws any camera; `--cpu` does it without a GPU, under a second a picture for some hundred thousand splats.
- `evsplat.py move` carries a room into another solve's space.

Needs a CUDA GPU for training (tested on a 16 GB Pascal card; a small room uses under 2 GB).
