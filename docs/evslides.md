# evslides.py: which slide is showing

Works out which slide is on the room's display at each moment, from cameras that see the display, from a
screen recording, or both. Times are in event time when the sync file of `evsync.py scan` is given.

    evslides.py track CAM_1.MTS CAM_2.MTS --deck PAGES --sync EVENT.json --save-deck EXTRA -o cam.json --sheet cam.jpg
    evslides.py track SCREEN.mp4 --screen --save-deck DECK -o screen.json
    evslides.py event cam.json cam2.json screen.json --sync EVENT.json -o slides.json --sheet slides.jpg

- `PAGES` is a folder of page images, in page order by name. Without a deck the tool makes one from what it
  sees. With several cameras and no deck, run the camera that sees the whole display first and give the slides
  it saved to the others as their deck.
- Slides that are on the display but not in the deck are reported as "captured" and saved as straightened pictures.
- A change is timed to the frame (to the field for interlaced video).
- `--people DIR` (masks made by `evpeople.py mask`) keeps a presenter in front of the display from looking like a
  new slide, and out of the saved pictures. `--stills` reads the frames saved with the masks for the
  first pass, which is much faster than decoding the video.
- `--jobs N` works on N parts of a long recording side by side; `--keep FILE` keeps the first pass for a second run.
- `event` joins the recordings and lists how far apart each pair of cameras shows the same changes. That checks
  the sound sync without using sound: sound reaches a far microphone later, pictures do not wait.
- Look at the sheet before you rely on the result: each page is shown beside the view it was matched to.

Limits: an added slide with the same arrangement as a deck page and only other words can be reported as that page;
a stretch where the camera looked elsewhere can be taken for the display (marked "doubtful", and "unseen" in the
joined timeline; `--until NAME=T` cuts off the end of a recording); pages shown for less than a tenth of a
second are not found.

Needs ffmpeg, numpy and OpenCV. CPU only. Test: `tests/test_evslides.py` (synthetic video, two to three minutes).
