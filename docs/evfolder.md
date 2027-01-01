# evfolder.py: what is in an event folder

An event nobody has edited has no project to read, only a folder of files. `evfolder.py` describes it from the
file headers alone (ffprobe, exiftool, and the chunk list of WAV files). Nothing is decoded.

    python3 evfolder.py FOLDER --root ROOT --outdir DIR [--cache DIR] [--verify] [--stills]
    python3 evfolder.py --all ROOT --outdir DIR [--skip-done] [--cache DIR] [--stills]
    python3 evfolder.py FOLDER ... --more FILE      # FILE: {"event": ["/full/path", ...]}, recordings of the event kept elsewhere

It writes one JSON file per event (named like the events of `kdsession.py`) and prints a table. It finds:

- **Files.** Length, streams, picture size, frame rate, interlacing, sound format, the file's own first timestamps
  (the same fields as `probe()` in `evsync.py`), and the recording time and device written inside the file: MP4/MOV
  creation time, make, model, serial number and lens; the broadcast-wave header of a WAV; the date, time, make,
  mode and timecode a camcorder writes into its video stream; and what the file says about the lens as the clip
  started (`optics`: focal length for a DSLR clip, aperture, stabiliser). File dates on disk are not used.
- **Recordings.** A camera's chain of files (timestamps that run on, as `follows()` in `evsync.py`, and the
  embedded times must not contradict it), a recorder's side-by-side files, a file that stopped at the 2 or 4 GB
  limit with the one after it. A sound file that goes with one clip is attached to the clip.
- **Devices.** Recordings that look alike and never overlap are one device. Each camera gets its runs of file
  numbers (`number_runs`: a second run means another memory card) and the time zone its clock is set to.
- **What each recording is.** Camera, sound recorder, screen recording, or derived, with how sure and why.
  Derived files are found cheaply: same size and same first and last bytes; named as the render target of a
  project; written by editing software; as long as another file to the sample and named after it; a mono file
  for each side of a stereo file; as long as a whole chain. `--verify` reads three seconds of uncompressed sound
  from such pairs to confirm.
- **Clocks.** A recorder whose date was never set, or does not fit the folder name or the other recorders, is
  reported and left off the timeline. Clocks are judged per recorder and day, so an old clip left on a card is
  "another day", not a wrong clock. When two recorders disagree and the folder name does not settle it, a clock
  set to a far-off time zone loses; failing that the larger part is kept and a warning says nothing settled it.
- **Timeline.** From the trusted clocks: which recordings could overlap, how many cameras ran at once (as
  written, and the most that is possible), and the hours recorded.

`--cache DIR` keeps what was read, so a second run does not touch the recordings. Test: `python3 tests/test_evfolder.py`
(synthetic files only, about 30 s, 72 checks).

Limits:

- Times are what each device's clock wrote. Two hand-set clocks can differ by minutes, so "cameras at once" is a
  count to plan with, not an alignment. `evsync.py` does the alignment from the sound.
- A camcorder's recording time is read by exiftool. Without exiftool, camcorders of one format cannot be told apart.
- An MP4 or MOV creation time is taken as UTC unless the file also carries a local time. A camera that writes local
  time there is placed wrong by its zone offset.
- Recordings that look alike and never overlap are put down to one device. Two cameras of one model with the same
  settings, used one after the other, count as one.
- Camcorder files carry no serial number and no zoom setting. Which body is which across events has to come from
  file numbers, timecode and clock error.
- Where a recorder leaves both a stereo file and mono files of the same sound, which of them it wrote is a guess
  unless one set carries the recorder's marks. The JSON says so.
- Copies are found by size, length, name and header. A copy with a new name and a different length is not found
  here; `evsync.py event` finds those by their sound.
