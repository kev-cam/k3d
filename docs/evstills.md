# evstills.py: the photographs of each event

Stills are usually kept apart from the video, in a
photo tree ordered by year and date; older events also keep some cameras' clips there.
`evstills.py index TREE --index I.jsonl` reads the capture data of every still and clip with exiftool
(time, body, lens, focal length, aperture, exposure, ISO, size, orientation, flash). It writes nothing
to the tree and can be run again while the tree is still being copied: only new files are read.
`evstills.py match --index I.jsonl --events ROOT -o OUT` lists for each event the stills and clips
taken during it (`OUT/<ORG>__<EVENT>.json`, table `OUT/events.md`) and says how well each moment is
known, and from what evidence:
same camera (the body also filmed the event: 2 s), flash (`evstills.py flash`: the still's flash is
seen in the video for one frame, which also measures that body's clock for its other stills), page
(`evstills.py page`: the still shows a page of the slides and the slide timeline says when that page
was up), or hour step (nothing but two clocks set by hand: 30 minutes, with whole-hour zone errors
detected). Give `--sessions` a kdsession result and recordings that an event's editing projects use
count as that event's recordings wherever they are kept; give `--timelines` the evsync results and
every still also gets its event time, and the recording cameras' clocks are measured against each
other. Give `--slides` the evslides results and stills in which `page` found a page use them.
Camera clocks set by hand were found 8 and 30 minutes apart at real events, and two cameras
were a month out: never order recordings by embedded time alone. On real recordings
the flash pairing worked at one event of five: eight flashes timed 80 stills to 0.7 s, where the
two clocks were nine minutes apart (confirmed on eight later stills that the pairing did not use).
At the others the flashes seen were other people's, or the camera could not see the flash. `page`
found a page in one real still, which gave a list of possible stretches, not a moment.
`evstills.py develop EVENT.json -o DIR` turns an event's stills into 16-bit pictures for the 3D rebuild, from the raw
file whenever there is one. All photos of a run get one white balance and one brightness scale, so a wall looks the same
in each. Nothing is smoothed, so they are noisier than the camera's own JPEGs. With `--size` the light is averaged before
anything below black is cut off; at full size the darkest parts keep a slight purple cast.
Tests: `python3 tests/test_evstills.py` (the page part needs a Python with OpenCV) and `python3 tests/test_evstills_develop.py` (needs rawpy and OpenCV).
