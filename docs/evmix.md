# evmix.py: one sound track from all microphones

Takes the timeline `evsync.py` writes and treats every channel of every recording as one microphone.

    python3 evmix.py EVENT.json -o OUTDIR [--threads N] [--room] [--plain]

Each microphone is moved onto the event clock with its drift corrected (`stems/`), lined up with the talker as the
delay changes, and added with weights that follow, band by band, how clean it is at that moment. Clipped stretches and
dropouts get weight zero, so the others fill them in. Steady noise left in the sum is turned down by a limited amount.
Nothing is generated and no neural processing is used. Out come `mix.wav`, the stems, `segments.json` (speaker, audience
or nobody), `delays.json`, and a report with the measures before and after and every repaired stretch.

- `evmix.py` tells the speaker from people in the audience by where the sound comes from. It learns from the event itself which
  place most of the speech comes from, and marks the seconds that come from somewhere else. Nothing has to be measured or set.
- This needs one recorder with two or more microphones a few centimetres apart (most portable recorders and some cameras).
  Without one, questions are found only when a microphone stands near the person who asks, or when cameras stand near the seats.
- A host who speaks from another spot may be marked as audience. Very short questions, and questions from a seat in line with
  the speaker, can be missed.
- Loud moments such as applause are turned down on their own, so that speech keeps its level.
- Most of the gain in speech over pauses comes from turning down the pauses; speech over the noise beneath it gains far less.

Test: `python3 tests/test_evmix.py` (synthetic room, about two minutes).
