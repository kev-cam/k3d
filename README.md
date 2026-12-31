# k3d

Rebuild a recorded event from all the video, stills and audio that exist of it,
then edit the result: new camera angles, unwanted objects removed, clearer sound.
Works alongside Kdenlive, with Blender for the 3D side.

First target: old talks shot with two or more cameras plus HD stills from an SLR.

## Status

| Stage | State |
|---|---|
| 1. Audio sync (offset and clock drift) | working on synthetic recordings; not yet run on real footage |
| 2. Read clips and manual alignment from `.kdenlive` sessions | working on Kdenlive 22-24 sample projects and synthetic old ones |
| 2b. Group sessions by room | planned |
| 3. Audio rebuild from all microphones | planned |
| 4. Camera solve from video and stills | planned |
| 5. Static scene as Gaussian splats | planned |
| 6. Moving people, deblurring | planned |
| 7. Blender: new angles, object removal | planned |
| 8. Remote GPU jobs (vast.ai) | planned |

## evsync.py

Needs Python 3, numpy, scipy and ffmpeg.

    python3 evsync.py scan  REF CAM [CAM ...] -o event.json   # measure
    python3 evsync.py align CAM REF OUTPUT.mkv                # conform CAM to REF

Each camera is modelled as `t_ref = rate * t_cam + offset`, in seconds.

To use it as a Kdenlive custom clip job (untested so far), make `evsync.py`
the executable, set the output extension to `mkv`, and use the arguments:

    align {source} {param1} {output}

where `param1` is the path of the reference recording.

Limits:

- Assumes each file is continuous. Pauses or dropped frames give a warning, not a fix.
- Sound takes about 29 ms to cross 10 m, so widely spaced cameras can be off by
  up to a frame until their positions are solved.

Test (synthetic, takes about two minutes):

    python3 tests/test_evsync.py

## kdsession.py

Needs only Python 3. Read-only: never changes projects or media.

    python3 kdsession.py ~/Videos --media /mnt/archive -o sessions.json

Lists each project's sources, which are missing or moved, and how recordings
used at the same time were lined up by hand (`t_ref = t_cam + offset`).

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

Generated speech can change words. Anything synthesised is kept as a separate
track, and transcripts before and after are compared to flag differences.

## Principles

- Prefer captured pixels and sound over invented ones.
- Mark what was invented (confidence mask for video, separate track for audio).
- No footage, stills or session files in this repository.
