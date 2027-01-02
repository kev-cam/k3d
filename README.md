# k3d

Rebuild a recorded event in 3D from all the video, stills and audio that exist of it.
Two things come out of the rebuild:

- a professional-grade video: camera angles chosen afterwards, unwanted objects
  removed, clearer sound;
- a seat in the room: someone with VR glasses can sit in as if they had been there.

Most of these events are kept for their historical interest, so what was really
recorded comes first and anything invented is marked (see Principles).

Editing by hand takes enough effort that some events never get edited. The aim is a
finished result without that work. Kdenlive sessions are used where they exist (they
hold the sources and a trusted alignment), but an event needs none. Blender does the 3D side.

First target: old talks shot with two or more cameras plus HD stills from an SLR.

## Status

"One real event" means one talk of 70 minutes, filmed with two tripod cameras and a third
carried round the room, taken through every stage.

| Stage | Tool | State |
|---|---|---|
| 1. Sync by sound (offset and clock drift) | `evsync.py` | works; 34 real events placed on one clock each, checked against hand alignment where there is one |
| 2. Read `.kdenlive` sessions | `kdsession.py` | works on real projects from Kdenlive 16.04 to 26.12 |
| 2b. Group events by room | `evrooms.py` | works on rooms with some detail; bare walls still need a person |
| 2c. Events that were never edited, and photographs | `evfolder.py`, `evstills.py` | work |
| 3. One sound track from all microphones | `evmix.py` | works on three real events; measured, not yet judged by ear |
| 3b. Transcript, captions, places to cut | `evwords.py` | works; technical terms need proofreading |
| 3c. Which slide was showing | `evslides.py` | works on three real events |
| 4. Camera solve | `evcam.py` | one real event: 133 of 156 views, both tripods; scale estimated |
| 5. The room as Gaussian splats | `evsplat.py` | one real room, recognisable; smeared where few cameras looked |
| 6. People | `evpeople.py` | masks and tracks for whole recordings; the speaker cut out for minutes at a time. People are not rebuilt in 3D |
| 7. Blender: new angles | `blender/` | scene and camera moves work; picture quality waits for a better room |
| 7b. Object removal, deblurring | | planned |
| 8. Remote GPU jobs | | not needed so far |
| 9. The finished video | `evdirect.py` | one real talk edited and rendered with no hand work; not yet with views from the rebuild |
| 10. VR seat | `viewer/` | works in a browser and an emulated headset; not tried on a real one |

## Tools

Every tool is one Python file that says at its top what it does and how to call it. Longer descriptions, with
what was measured and what does not work:

[evfolder](docs/evfolder.md) ·
[evstills](docs/evstills.md) ·
[evrooms](docs/evrooms.md) ·
[evsync event](docs/evsync-event.md) ·
[evmix](docs/evmix.md) ·
[evwords](docs/evwords.md) ·
[evslides](docs/evslides.md) ·
[evpeople](docs/evpeople.md) ·
[evcam](docs/evcam.md) ·
[evsplat](docs/evsplat.md) ·
[evdirect](docs/evdirect.md) ·
[blender](blender/README.md) ·
[viewer](viewer/README.md)

The order for one event: `evsync.py event` puts every recording on one clock; `evmix.py`, `evslides.py` and
`evwords.py` make the sound, the slide timeline and the captions; `evdirect.py` makes the video from these.
For the rebuild, `evpeople.py` masks the people, `evcam.py` finds the cameras, `evsplat.py` trains the room, and
`viewer/` and `blender/` show it.

Where results go: into a folder named `k3d` inside the event's own folder, beside the recordings they were made from.
What several events share, such as the model of a room, goes into `k3d/rooms/<room>` at the top of the video tree. The tools
that search folders for recordings, photographs and projects never look into a folder named `k3d`.

Everything runs on one computer and nothing is sent anywhere. Needed by all: Python 3, numpy, scipy, ffmpeg. Some
need OpenCV, exiftool or PyTorch with a CUDA GPU; each says so. Each tool has a test on made-up recordings in `tests/`.

## evsync.py

Needs Python 3, numpy, scipy and ffmpeg.

    python3 evsync.py scan  REF CAM [CAM ...] -o event.json   # measure
    python3 evsync.py align CAM REF OUTPUT.mkv                # conform CAM to REF

Each file is modelled as `t_ref = rate * t_cam + offset`, in seconds.

Both times are the files' own timestamps, which need not start at zero. In
camcorder files the audio starts up to a tenth of a second before the first video
frame, so "from the start of the file" is not one moment; timestamps are.

`clip_offset` is the same result the way an editor shows it, with each clip
counted from its first video frame: `t_ref_clip = rate * t_cam_clip + clip_offset`.
It compares directly with the offsets `kdsession.py` reads from a project.

A camcorder splits a long recording into files of about 2 or 4 GB, and the
timestamps run on from one file to the next. `scan` finds such files and fits the
whole recording as one clock (`recordings`, and `in_recording` for each file),
which also places a file with too little sound to be matched alone. Drift measured
over the whole recording is far steadier than over one file.

To use it as a Kdenlive custom clip job (untested so far), make `evsync.py`
the executable, set the output extension to `mkv`, and use the arguments:

    align {source} {param1} {output}

where `param1` is the path of the reference recording. The output starts where
an editor starts the reference clip and has its length, so it drops in beside it.

Limits:

- Assumes each file is continuous. Pauses or dropped frames give a warning, not a fix.
- Sound takes about 29 ms to cross 10 m, so a camera's pictures can be off by up to a
  frame; `evsync.py picture` measures it from slide changes (docs/evsync-event.md).

Test (synthetic, takes about three minutes):

    python3 tests/test_evsync.py

## kdsession.py

Needs only Python 3. Read-only: never changes projects or media.

    python3 kdsession.py ~/Videos --media /mnt/archive -o sessions.json

For each project it lists the sources, where they are now, and how recordings
used at the same time were lined up by hand (`t_ref = t_cam + offset`).

Camera file names repeat from one event to the next, so a source is identified
by the size and hash Kdenlive stored when the clip was added, not by its name:

| State | Meaning |
|---|---|
| present | at the recorded path, same size and hash |
| moved | found under `--media` by size and hash, whatever it is called now |
| changed | a file is at the recorded path, but it is not the one the project used |
| unreadable | at the recorded path with the right size, but it cannot be opened |
| same name only | the project stored no size or hash; matched by name, unchecked |
| missing | not found |

Projects are grouped into events by folder, `<organization>[/<sub org>]/<event date>`
below the scanned one; Kdenlive's backup folders count with the event above them.
The closing table gives, per event, the number of projects, the most video and
audio recordings running at once, and how many recordings and stills were found.

Test: `python3 tests/test_kdsession.py`

## Shared rooms

Many talks were filmed in the same rooms, so the room is modelled once from all of them:

- **Room layer:** walls, ceiling, fixed fittings. Fitted from every session in that room.
- **Session layer:** chairs, lectern position, lighting, exposure. Fitted per event.
- **Moving layer:** people. Fitted per event, frame by frame.

Each session is registered to the room before it adds to it, and anything that
disagrees with the room goes to the session layer instead of blurring the room.

## Audio plan

1. Align every microphone with `evsync.py`, then track the remaining delay to the speaker.
2. Remove hum, steady noise and room echo using all channels together.
3. Combine channels by frequency band, weighting whichever is cleanest at each moment.
4. Repair clipping and dropouts from another channel where one is intact.
5. Optional neural enhancement, blended in and never the only output.
6. Keep where each sound comes from (speaker, audience, room), so it can be played
   back for any seat and not only as one mix.

Generated speech can change words. Anything synthesised is kept as a separate
track, and transcripts before and after are compared to flag differences.

## Principles

- Prefer captured pixels and sound over invented ones.
- Mark what was invented (confidence mask for video, separate track for audio).
- No footage, stills or session files in this repository.

## Licence

Copyright (C) 2026-2027 the k3d authors.

k3d is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option)
any later version. It comes without any warranty. The full text is in [LICENSE](LICENSE). Blender, whose
Python interface `blender/` uses, is under the GPL too.

What you make with these tools (videos, scenes, sound, captions) is yours and is not covered by it.

Third-party software and learned models are fetched or installed separately, not stored here, and keep their own licences.
