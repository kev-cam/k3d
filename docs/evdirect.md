# evdirect.py: the finished video, with no hand editing

```
evdirect.py style  FOLDER -o style.json                  measure how existing Kdenlive projects were edited
evdirect.py plan   event.json -o talk.json --tight talk-tight.json --style style.json --proxy DIR \
                   --audio mix.wav --slides slides.json --cuts cuts.json --words words.json \
                   --segments segments.json --captions words.srt              choose the shots
evdirect.py render talk.json -o talk.mp4 --jobs 4        render with ffmpeg, in pieces, restartable
evdirect.py check  talk.json talk.mp4                    hold the render against the camera files
evdirect.py mlt    talk.json -o talk.mlt                 the same edit as an MLT project, to adjust by hand
```

`plan` reads the timeline written by `evsync.py event`. It looks at every camera (small frames, four
a second) and works out when each was being moved and where a display is in its picture. Rules:
never a camera while it is panned, zoomed or not recording; cuts fall in pauses of the speech; when
a slide changes the camera that sees the display best comes on and stays for the reading time;
shot lengths are drawn from the lengths measured in the owner's projects; a hand-held camera comes
in as short inserts while it is steady; every frame is placed through the drifting clock of its
camera, and by the measured offset of its picture against its sound if the timeline has one
(`evsync.py picture`). Every shot carries a line saying why it was chosen. A source is a camera, a
slide image, a title card or a virtual camera (`--virtual NAME=FILE`, a view rendered from the 3D
rebuild on event time): the chooser treats them alike.

**Light and colour.** A camera that films a bright display leaves the speaker in the dark. `plan`
measures the wall round the display in every steady stretch of every camera; `render` brings that wall
to one level and one colour in all of them with a curve that cannot clip, and keeps the display as it was filmed
behind a soft mask whose edge lies in the display's black frame. The other cameras' display white is
matched to the camera that sees the display best. `--no-grade` shows the cameras as filmed.

**What could go.** Nothing is left out by itself. With `--words`, `--segments` and a camera that sees the display, `plan`
lists what is before the greeting, after the last thanks, breaks in which nobody speaks, and question time.
`--tight FILE` writes a second shot list without the first three; questions are only pointed out (`--drop A-B`).
Both lists share their shots, so the second render makes only the few pieces that differ.

Better inputs are used when they exist; without them `plan` uses the reference recording, the slide
changes a camera saw, and pauses found from the sound level.

`render` writes H.264 1080p with AAC sound, loudness moved to -16 LUFS. `check` picks frames at
random and finds which source frame each one shows; it works the grade out again in numpy, apart from
the render's filters, and compares levels inside and outside the display; it looks for black, frozen and burnt-out picture.

What was verified, and how:
- `tests/test_evdirect.py` (40 checks in 8 parts side by side: 83 s on a quiet machine, 7 min 14 s on a heavily loaded one): no shot from a camera during a planted pan; slide changes shown within
  1.6 s and held; cuts in pauses; every rendered frame from the planned camera and within 0.5 frame of
  its clock, also after a long take with 0.1% drift; sound within 10 ms; a planted picture offset moves
  the picture and not the sound; two cameras of a dim room that differ by 50 levels come out within 2,
  with the display unchanged within 3; greeting, thanks and a silent break found; `check` fails a
  planted wrong grade and planted wrong clocks; the MLT project played by `melt` gives the same frames.
- A real talk of 71 minutes with three cameras: every frame planned is there (127,644); 19 random frames that could be told apart lie within 0.48 frame of
  the clock; levels outside the display within 0.65 of 255 of the grade worked out separately, inside it within 1.49 of the
  camera file; no burnt-out display, no black and no frozen stretch. The first render had frozen stretches from a
  disk that refused reads for a moment; `check` found them, and `render` now makes such pieces again by itself.
- The MLT project was played with `melt` only. **Kdenlive itself has not been tried.**

Known limits: slides are shown as the camera filmed them unless a slide timeline with images is
given (`--slide-layout`); the MLT project shows the cameras as filmed; the grade is one setting per
steady stretch, so a room light that is switched stays visible; lifted shadows show some noise;
rendering with the grade takes about three times the processor time of a plain one.
