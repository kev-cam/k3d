# evsync.py event, evsync.py picture: a whole event on one clock

- `evsync.py event FOLDER... -o event.json` puts every recording of an event on one clock with no reference named: it
  decodes each file's sound once into a cache, joins the files of a split recording, leaves out derived files (finished
  edits, normalised copies, single channels saved as files, duplicates, mixes and cuts) with a reason each, ties files that
  share a clock exactly (a multi-track recorder's files, a clip and its sidecar sound file), picks as reference the recording
  that shares sound with the most others, places the rest on it, through another recording where needed, and checks the
  result round loops.
- A wrong place is worse than none. Matches that contradict each other, or the clock inside the camera, are set aside and
  listed with the reason; each recording says whether a second one confirms its place and how well they agree. Recordings
  that share no sound with the rest get their own clock, with the camera's clock saying to about a second where they belong.
- `evsync.py picture event.json` measures how far each camera's pictures are off. Sync by sound puts a camera's pictures too
  early by the time sound took to reach its microphone (2.9 ms per metre), and a camera can also record its own picture and
  sound out of step by tens of milliseconds. Slide changes or lights that two cameras both see show the difference between
  them, which holds both causes; `--distance FILE METRES` for one camera adds the sound's way for all. The offset is written
  beside the sound result: show a picture at `rate * t + offset + picture.offset`. Count on it to two or three times the
  error it states.
- `scan` reports a file that is too short or has no sound and goes on.
- `tests/test_evsync.py` runs its parts side by side; `tests/test_evsync.py picture` (or `late`, `early`, `event`, `odd`,
  `trust`) runs one.
